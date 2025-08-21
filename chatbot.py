import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

def load_model(model_id=MODEL_ID):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    model.eval()
    return tokenizer, model

def generate_reply(tokenizer, model, messages, max_new_tokens=256, temperature=0.7, top_p=0.9):

    try:
        input_ids = tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True
        )
        attention_mask = torch.ones_like(input_ids)
    except Exception:

        prompt = messages[-1]["content"]
        encoded = tokenizer(prompt, return_tensors="pt", padding=True)
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )


    new_tokens = output_ids[0, input_ids.shape[-1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return text.strip()


def main():
    tokenizer, model = load_model(MODEL_ID)
    conversation = [
        {"role": "system", "content": "You are a kind, helpful assistant. Make it simple"}
    ]

    while True:
        user = input("You: ")
        if user.lower() in ["exit", "quit"]:
            print("Bot: bye")
            break

        conversation.append({"role": "user", "content": user})
        reply = generate_reply(tokenizer, model, conversation)
        print("Bot:", reply)
        conversation.append({"role": "assistant", "content": reply})

if __name__ == "__main__":
    main()
