"""Run the audio encoder on CPU for the native Omni-Life worker."""


def attach_cpu_audio(model, torch):
    from transformers.utils import ModelOutput

    decoder_device = model.llm.get_input_embeddings().weight.device

    def transfer(value, device):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, ModelOutput):
            return type(value)(**{name: transfer(item, device) for name, item in value.items()})
        if isinstance(value, dict):
            return {name: transfer(item, device) for name, item in value.items()}
        if isinstance(value, (tuple, list)):
            return type(value)(transfer(item, device) for item in value)
        return value

    def receive(_module, args, kwargs):
        return transfer(args, "cpu"), transfer(kwargs, "cpu")

    def reply(_module, _args, result):
        return transfer(result, decoder_device)

    for module in (model.apm, model.audio_projection_layer, model.audio_avg_pooler):
        module.to("cpu")
        module.register_forward_pre_hook(receive, with_kwargs=True)
        module.register_forward_hook(reply)
