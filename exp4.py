from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Load pretrained conversational model
model_name = "microsoft/Phi-3-mini-4k-instruct"

print("Loading model... Please wait.")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

print("\nChatbot: Hello! Type 'exit' to end the conversation.\n")

chat_history_ids = None

while True:
    # Get user input
    user_input = input("You: ")

    # Exit condition
    if user_input.lower() == "exit":
        print("Chatbot: Goodbye! Have a nice day.")
        break

    # Tokenize user input
    inputs = tokenizer(
        user_input + tokenizer.eos_token,
        return_tensors="pt"
    )

    new_input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    # Append conversation history
    if chat_history_ids is not None:
        bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1)

        # Create attention mask for complete conversation
        attention_mask = torch.ones_like(bot_input_ids)
    else:
        bot_input_ids = new_input_ids

    # Generate chatbot response
    with torch.no_grad():
        chat_history_ids = model.generate(
            bot_input_ids,
            attention_mask=attention_mask,
            max_length=1000,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.95
        )

    # Decode only the new response
    response = tokenizer.decode(
        chat_history_ids[:, bot_input_ids.shape[-1]:][0],
        skip_special_tokens=True
    )

    print("Chatbot:", response)