from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import torch
from torch.nn import functional as F

from managed import express_step
from session import RANK, STOPS, Session
from train import STARTS, EXPRESS, advantages, clipped_loss, reward, train


def supervised(logits):
    return F.cross_entropy(logits, EXPRESS)


class SessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.session = Session()

    def test_initial_policy_follows_local_train(self):
        logits = self.session.policy(STARTS)
        self.assertTrue(torch.equal(logits.argmax(1), (STARTS + 1) % STOPS))
        self.assertTrue(torch.equal(logits, self.session.policy.base.T))

    def test_updates_only_change_low_rank_adapter(self):
        policy = self.session.policy
        original = policy.base.clone()
        train(self.session, 10)
        self.assertTrue(torch.equal(original, policy.base))
        self.assertFalse(policy.base.requires_grad)
        self.assertEqual(sum(p.numel() for p in policy.parameters()), 2 * RANK * STOPS)
        self.assertEqual(torch.linalg.matrix_rank(policy.b @ policy.a).item(), RANK)
        torch.testing.assert_close(policy(STARTS), (original + policy.b @ policy.a).T)

    def test_accumulation_precedes_adam(self):
        s = self.session
        before = s.policy.b.clone()
        s.forward_backward(STARTS, supervised)
        first = s.policy.b.grad.clone()
        s.forward_backward(STARTS, supervised)
        torch.testing.assert_close(s.policy.b.grad, first * 2)
        self.assertTrue(torch.equal(before, s.policy.b))
        s.optim_step()
        self.assertFalse(torch.equal(before, s.policy.b))
        self.assertFalse(s.pending)
        self.assertEqual(s.updates, 1)

    def test_no_empty_update(self):
        with self.assertRaises(RuntimeError):
            self.session.optim_step()

    def test_reject_nonfinite_loss(self):
        with self.assertRaises(ValueError):
            self.session.forward_backward(STARTS, lambda x: x.sum() * float("nan"))
        self.assertFalse(self.session.pending)

    def test_samples_follow_updated_policy_and_are_detached(self):
        s = self.session
        train(s, 10)
        actions, old = s.sample(STARTS, 8)
        self.assertEqual(actions.shape, (STOPS, 8))
        self.assertFalse(old.requires_grad)
        torch.testing.assert_close(old, s.policy(STARTS).log_softmax(1).gather(1, actions))
        train(s, 12)
        self.assertFalse(torch.equal(old, s.policy(STARTS).log_softmax(1).gather(1, actions)))

    def test_sample_count_must_be_positive(self):
        with self.assertRaises(ValueError):
            self.session.sample(STARTS, 0)

    def test_reward_wraps_at_station_zero(self):
        actions = (EXPRESS[:, None] + torch.tensor([0, 1, -1, 2])) % STOPS
        torch.testing.assert_close(reward(actions), torch.tensor([[1., .25, .25, 0.]]).repeat(STOPS, 1))

    def test_advantages_normalized_within_each_group(self):
        actual = advantages(torch.tensor([[1., 1.], [0., 1.], [.25, 0.]]))
        torch.testing.assert_close(actual, torch.tensor([[0., 0.], [-1., 1.], [1., -1.]]))

    def test_clipping_for_both_signs(self):
        # Relative to 50/50, the two actions now have ratios of 1.8 and 0.2.
        logits = torch.tensor([[.9, .1]]).log().requires_grad_()
        old_logp = torch.full((1, 2), .5).log()
        loss = clipped_loss(logits, torch.tensor([[0, 1]]), old_logp, torch.tensor([[1., -1.]]))
        self.assertAlmostEqual(loss.item(), -0.2, places=6)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_both_phases_learn(self):
        rows = train(self.session, 50)
        key = "mean_exact_probability"
        self.assertLess(rows[0][key], rows[10][key])
        self.assertLess(rows[10][key], rows[-1][key])
        self.assertGreater(rows[-1][key], .80)
        self.assertEqual(self.session.updates, 50)

    def test_no_partial_checkpoint(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "state.pt"
            self.session.forward_backward(STARTS, supervised)
            with self.assertRaises(RuntimeError):
                self.session.save_state(path)
            self.assertFalse(path.exists())

    def test_reject_half_round_and_backwards_targets(self):
        train(self.session, 12)
        for target in (10, 13):
            with self.assertRaises(ValueError):
                train(self.session, target)

    def test_restore_replays_adam_and_sampling(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "state.pt"
            train(self.session, 24)
            self.session.save_state(path)
            resumed = Session.restore(path)
            self.assertEqual(train(resumed, 50), train(self.session, 50))
            self.assertTrue(torch.equal(resumed.rng.get_state(), self.session.rng.get_state()))
            for p, q in zip(resumed.policy.parameters(), self.session.policy.parameters()):
                self.assertTrue(torch.equal(p, q))
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    self.assertTrue(torch.equal(resumed.optimizer.state[p][key],
                                                self.session.optimizer.state[q][key]))


class ManagedTests(unittest.TestCase):
    def test_response_only_loss_and_fresh_sampler(self):
        sdk = MagicMock()
        sdk.ModelInput.from_ints.side_effect = list
        sdk.Datum.side_effect = SimpleNamespace
        client = MagicMock()
        tokenizer = client.get_tokenizer.return_value
        tokenizer.encode.side_effect = lambda s, **kwargs: list(s.encode())
        tokenizer.eos_token_id = 0
        tokenizer.decode.return_value = " 1"
        sampler = client.save_weights_and_get_sampling_client.return_value
        sampler.sample.return_value.result.return_value.sequences = [SimpleNamespace(tokens=[32, 49])]
        _, answer = express_step(client, sdk)
        self.assertEqual(answer, " 1")
        batch, = client.forward_backward.call_args.args
        self.assertEqual(len(batch), STOPS)
        for station, item in enumerate(batch):
            fields = item.loss_fn_inputs
            self.assertEqual(len(item.model_input), len(fields["weights"]))
            self.assertEqual(item.model_input[1:], fields["target_tokens"][:-1])
            learned = bytes(t for t, w in zip(fields["target_tokens"], fields["weights"]) if w)
            self.assertEqual(learned, f" {(station + 2) % STOPS}".encode() + bytes([0]))
        calls = [op[0] for op in client.mock_calls]
        self.assertLess(calls.index("optim_step().result"), calls.index("save_weights_and_get_sampling_client"))
        sampler.sample.assert_called_once()


if __name__ == "__main__":
    unittest.main()
