import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline, TextGenerationPipeline

# Parameters are fixed for now, to be tested

def load_model(model_id: str, quantization: bool = False) -> TextGenerationPipeline:
    """Load a model and return a text-generation pipeline"""
    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Load the model with or without quantization
    if quantization:
        quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, quantization_config=quantization_config)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16)

    # Create a text generation pipeline
    text_gen_pipeline = pipeline("text-generation", 
                                 model=model, 
                                 tokenizer=tokenizer,
                                 max_new_tokens=400,
                                 do_sample=False,
                                 num_beams=1,
                                 return_full_text=False)

    return text_gen_pipeline