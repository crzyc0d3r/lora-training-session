"""Optional SageMaker example. Importing or running this module makes no calls."""

from session import STOPS


def express_step(client, sdk):
    """Train an existing billable LoRA session for one step and sample its new weights."""
    tokenizer = client.get_tokenizer()
    examples = []
    prompts = []
    for station in range(STOPS):
        message = f"The express runs two stops ahead modulo {STOPS}. Start {station}. End:"
        prompt = tokenizer.encode(message, add_special_tokens=False)
        answer = tokenizer.encode(f" {(station + 2) % STOPS}", add_special_tokens=False)
        if tokenizer.eos_token_id is not None:
            answer.append(tokenizer.eos_token_id)
        prompts.append(prompt)
        sequence = prompt + answer
        examples.append(sdk.Datum(
            model_input=sdk.ModelInput.from_ints(sequence[:-1]),
            loss_fn_inputs={
                "target_tokens": sequence[1:],
                "weights": [0.0] * (len(prompt) - 1) + [1.0] * len(answer),
            },
        ))

    backward = client.forward_backward(examples, loss_fn="cross_entropy")
    update = client.optim_step(sdk.AdamParams(learning_rate=5e-5))
    metrics = backward.result().metrics
    update.result()
    sampler = client.save_weights_and_get_sampling_client()
    params = sdk.SamplingParams(max_tokens=512)
    result = sampler.sample(prompts[-1], num_samples=1, sampling_params=params).result()
    return metrics, tokenizer.decode(result.sequences[0].tokens, skip_special_tokens=True)
