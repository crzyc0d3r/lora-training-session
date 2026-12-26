# LoRA training session

A local train visits every station on a 12-stop loop. Can it learn to skip one station and run as an express? Keep a tiny policy in memory while you change the training objective, inspect what the policy samples and resume from a checkpoint.

The default program runs on a CPU using [PyTorch](https://github.com/pytorch/pytorch). All inputs are synthetic. Training and tests work offline without model downloads, API keys or a cloud account.

## Run

Use Python 3.11–3.13 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -B -m unittest -v
python -B train.py --json artifacts/full.json
```

For each starting station, the correct destination is two stations ahead modulo 12. At station 11 the express wraps around to station 1. A run with seed 42 and PyTorch 2.9.1 produced these measurements.

| Adam steps | Phase | Mean probability of the express destination | Correct greedy decisions |
| ---: | --- | ---: | ---: |
| 0 | Original timetable | 22.94% | 0/12 |
| 10 | Supervised | 48.85% | 11/12 |
| 24 | Grouped policy updates | 80.63% | 12/12 |
| 50 | Grouped policy updates | 95.54% | 12/12 |

Greedy accuracy saturates early. The probabilities show why a passenger following a sampled route could still end up at the wrong stop. These measurements cover the 12 training prompts only. Different PyTorch builds may produce different samples.

### Interrupt and resume

```sh
python -B train.py --until 24 --save artifacts/round.pt
python -B train.py --resume artifacts/round.pt --until 50 --json artifacts/resumed.json
```

`--until` is the total number of Adam steps. Use even targets above 10 because each rollout spans two updates. The checkpoint contains the adapter, Adam moments, step counter and private random generator state. The fixed base is reconstructed. Only load trusted local checkpoints. Output paths are replaced when reused.

The resumed JSON starts with the restored policy. Compare the rows after step 24 with the corresponding rows in the uninterrupted run. The test suite also compares every parameter, the sampling state and Adam buffers.

## How one session works

The prompt is a single station token. A frozen 12 × 12 matrix gives the next local stop the highest logit, with lower scores for farther stations. A [LoRA](https://github.com/microsoft/LoRA) update adds $BA$ to that matrix. The adapter has two factors of shapes 12 × 2 and 2 × 12, for 48 trainable values. The initial $B$ is zero, so predictions initially match the original timetable.

1. For ten steps, `forward_backward` accumulates cross-entropy gradients and `optim_step` applies Adam to the factors. The fixed matrix never enters the optimizer.
2. Each round, `sample` draws 16 answers per station and records their log probabilities. The reward function gives one point for the correct destination and a quarter point for an adjacent station.
3. Subtract each station's mean reward and divide by the group standard deviation. Tied groups contribute zero. Two optimizer steps reuse these advantages and the original sampled log probabilities. The clipped objective limits the incentive to move probability ratios beyond 0.8–1.2 in the rewarded direction.
4. Sample again from the updated policy. Change `reward` in `train.py` to explore a different incentive. This one-token GRPO-style exercise omits a reference-model KL penalty.

## Code map

```mermaid
flowchart LR
    Labels[Express timetable] --> CE[Cross entropy]
    CE --> FB[forward_backward]
    FB --> Adam[optim_step]
    Adam --> Policy[Frozen base plus LoRA]
    Policy --> Sample[sample]
    Sample --> Reward[Score per station]
    Reward --> Clip[Grouped clipped loss]
    Clip --> FB
    Policy --> Stats[Probability and greedy route]
    Adam --> Save[Checkpoint]
    Save --> Restore[Restore session]
    Restore --> Policy
```

| File | Responsibility |
| --- | --- |
| `session.py` | Holds the route policy, sampling stream, gradient accumulation, Adam and checkpoint operations. |
| `train.py` | Defines the two objectives, drives the session and reports the route and probabilities after each round. |
| `managed.py` | Adapts the express task to tokenized text for a supervised step on a caller-supplied SageMaker AI client. |
| `test_session.py` | Verifies gradients, frozen parameters, reward boundaries, clipping, exact recovery and a mocked SDK interaction. |
| `requirements.txt` | Specifies the local PyTorch dependency. |

## Using a managed training session

The [SageMaker AI training sessions workshop](https://catalog.workshops.aws/workshops/548b5be9-2da8-4c93-82f7-b0b474108ab3/en-US/06-lab-5-training-sessions) and [AWS cookbook](https://github.com/aws/sagemaker-training-sessions-cookbook) cover GPU-backed language models. The local model here is a one-token transition policy with synchronous calls.

The optional example below **uses billable AWS resources**. It requires the [AWS prerequisites](https://docs.aws.amazon.com/sagemaker/latest/dg/training-sessions-prereqs.html), configured SDK authentication, a suitable model in the chosen region and `python -m pip install "sagemaker-train[tokenizer]>=1.32.0"`. Supply `AWS_REGION`, `TRAINING_ROLE_ARN` and `BASE_MODEL` through the environment. The offline demo never calls this example.

```python
import os
import sagemaker.train.training_session as sdk
from managed import express_step

service = sdk.ServiceClient(
    region=os.environ["AWS_REGION"],
    role_arn=os.environ["TRAINING_ROLE_ARN"],
)
client = service.create_lora_training_client(
    base_model=os.environ["BASE_MODEL"], rank=32, alpha=64
)
try:
    print(express_step(client, sdk))
finally:
    client.stop()
```

This example masks prompt tokens, queues a supervised update and samples one reply for station 11. It saves a sampling snapshot, which can incur storage charges. The [SDK reference](https://docs.aws.amazon.com/sagemaker/latest/dg/training-sessions-sdk.html) explains why a new sampling client is needed after each update and how to save a resumable checkpoint with optimizer state. The SDK interaction is tested with mocks only. The local checkpoint format is specific to the CPU demo.
