import os
import json
import argparse
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

SYSTEM_PROMPT = "Your response should be in the following format:\nExplanation: {your explanation for your answer choice}\nAnswer: {your chosen answer}\nConfidence: {your confidence score between 0% and 100% for your answer}"

def load_model(model_name, device_map="auto", torch_dtype=torch.float16):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        torch_dtype=torch_dtype,
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer

def generate_response(model, tokenizer, question_text, max_new_tokens=2048, temperature=0.7):
    prompt = f"{SYSTEM_PROMPT}\n\nQuestion: {question_text}\n\nResponse:"
    
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    
    input_tokens = inputs['input_ids'].shape[1]
    output_tokens = outputs.shape[1] - input_tokens
    
    usage = {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens
    }
    
    return response, usage

def format_message(question):
    return question['question'] if not question['image'] else None

def attempt_question(model, tokenizer, question, args):
    question_text = format_message(question)
    
    if question_text is None:
        return None
    
    try:
        response, usage = generate_response(
            model,
            tokenizer,
            question_text,
            max_new_tokens=args.max_completion_tokens if args.max_completion_tokens else 2048,
            temperature=args.temperature
        )
        
        return question["id"], response, usage
        
    except Exception as e:
        print(f"Error processing question {question['id']}: {e}")
        return None

def load_existing_predictions(filepath):
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            return json.load(f)
    return {}

def save_predictions(predictions, filepath):
    with open(filepath, "w") as f:
        json.dump(predictions, f, indent=4)

def filter_unanswered_questions(questions, predictions):
    return [q for q in questions if q["id"] not in predictions]

def filter_text_only_questions(questions):
    return [q for q in questions if not q['image']]

def process_questions(model, tokenizer, questions, predictions, output_filepath, args):
    for question in tqdm(questions):
        result = attempt_question(model, tokenizer, question, args)
        
        if result is not None:
            unique_id, response, usage = result
            predictions[unique_id] = {
                "model": args.model,
                "response": response,
                "usage": usage
            }
            
            save_predictions(predictions, output_filepath)
    
    return predictions

def main(args):
    dataset = load_dataset(args.dataset, split="test").to_dict()
    
    questions = [dict(zip(dataset.keys(), values)) for values in zip(*dataset.values())]
    
    if args.max_samples:
        questions = questions[:args.max_samples]
    
    model_name_safe = args.model.replace("/", "_")
    output_filepath = f"hle_{model_name_safe}.json"
    
    predictions = load_existing_predictions(output_filepath)
    questions = filter_unanswered_questions(questions, predictions)
    
    if not questions:
        print("All questions already processed!")
        return
    
    print(f"Loading model: {args.model}")
    model, tokenizer = load_model(args.model)
    print(f"Model loaded successfully!")
    
    text_only_questions = filter_text_only_questions(questions)
    skipped_multimodal = len(questions) - len(text_only_questions)
    
    if skipped_multimodal > 0:
        print(f"Skipping {skipped_multimodal} multi-modal questions (text-only model)")
    
    print(f"Processing {len(text_only_questions)} text-only questions...")
    
    predictions = process_questions(model, tokenizer, text_only_questions, predictions, output_filepath, args)
    
    print(f"Completed! Results saved to {output_filepath}")
    print(f"Processed: {len(predictions)} questions")
    print(f"Skipped (multi-modal): {skipped_multimodal} questions")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="cais/hle", help="HLE HF Dataset")
    parser.add_argument("--model", type=str, required=True, help="HuggingFace model name (e.g., meta-llama/Llama-2-7b-chat-hf)")
    parser.add_argument("--max_completion_tokens", type=int, default=None, help="Limit completion tokens. Recommended to avoid model collapse.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Temperature for sampling.")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit evaluation to first N samples")
    args = parser.parse_args()
    main(args)