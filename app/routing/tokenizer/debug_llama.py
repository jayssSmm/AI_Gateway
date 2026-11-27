from huggingface_hub import model_info

model = model_info(
    "meta-llama/Llama-Prompt-Guard-2-86M",
    token=True
)

print(model.id)