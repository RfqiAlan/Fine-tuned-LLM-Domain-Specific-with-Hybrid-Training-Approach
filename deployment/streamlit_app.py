"""
Streamlit Demo App for Fine-tuned LLM
"""

import streamlit as st
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import time

# Page configuration
st.set_page_config(
    page_title="Fine-tuned LLM Demo",
    page_icon="🤖",
    layout="wide"
)

@st.cache_resource
def load_model():
    """Load model with caching"""
    try:
        with open("training/config.yaml", "r") as f:
            config = yaml.safe_load(f)
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        
        base_model = AutoModelForCausalLM.from_pretrained(
            config["model_name"],
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
        
        model = PeftModel.from_pretrained(base_model, config["training"]["output_dir"])
        
        tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
        tokenizer.pad_token = tokenizer.eos_token
        
        return model, tokenizer, config
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None

def generate_response(model, tokenizer, instruction, max_length=200, temperature=0.7, top_p=0.9):
    """Generate response from model"""
    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_length,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "### Response:" in response:
        response = response.split("### Response:")[-1].strip()
    
    return response

def main():
    # Header
    st.title("Fine-tuned LLM Demo")
    st.markdown("**Mistral-7B + LoRA** | Domain-specific Q&A System")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("Settings")
        
        max_length = st.slider("Max Response Length", 50, 500, 200)
        temperature = st.slider("Temperature", 0.1, 1.5, 0.7)
        top_p = st.slider("Top-p", 0.1, 1.0, 0.9)
        
        st.markdown("---")
        st.header("About")
        st.markdown("""
        This model is fine-tuned using:
        - **Base Model**: Mistral-7B-Instruct-v0.1
        - **Method**: LoRA (Low-Rank Adaptation)
        - **Training Data**: Alpaca + Synthetic Q&A
        - **Domain**: Store policies & FAQ
        """)
        
        st.markdown("---")
        st.header("Sample Questions")
        st.markdown("""
        - Apa syarat pengembalian barang?
        - Berapa lama garansi elektronik?
        - Apakah bisa COD untuk area Palu?
        - Bagaimana cara klaim garansi?
        - Explain machine learning
        """)
    
    # Load model
    with st.spinner("Loading model... (this may take a few minutes on first run)"):
        model, tokenizer, config = load_model()
    
    if model is None:
        st.error("Failed to load model. Please check if training has completed.")
        st.info("Run `python training/train.py` first to train the model.")
        return
    
    st.success("Model loaded successfully!")
    
    # Chat interface
    st.header("Ask a Question")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Type your question here..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                start_time = time.time()
                response = generate_response(
                    model, tokenizer, prompt,
                    max_length=max_length,
                    temperature=temperature,
                    top_p=top_p
                )
                elapsed_time = time.time() - start_time
            
            st.markdown(response)
            st.caption(f"Generated in {elapsed_time:.2f}s")
        
        st.session_state.messages.append({"role": "assistant", "content": response})
    
    # Clear chat button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray;'>"
        "Fine-tuned LLM Demo | Built with Streamlit"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
