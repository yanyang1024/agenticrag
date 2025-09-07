import os
from typing import List, Dict, Any, Optional
from loguru import logger
from modelscope import AutoModelForCausalLM, AutoTokenizer

from config.config import config

class LocalLLM:
    """Local LLM using Qwen3-0.6B model"""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.model_name = config.LLM_MODEL_NAME
        self.device_map = config.DEVICE_MAP
        self.torch_dtype = config.TORCH_DTYPE
        self.max_new_tokens = config.QWEN_MAX_NEW_TOKENS
        self.temperature = config.QWEN_TEMPERATURE
        self.top_p = config.QWEN_TOP_P
        
        # Initialize model
        self._load_model()
    
    def _load_model(self):
        """Load Qwen3-0.6B model"""
        try:
            logger.info(f"Loading Qwen3 model: {self.model_name}")
            
            # Create model cache directory if it doesn't exist
            os.makedirs(config.MODEL_CACHE_DIR, exist_ok=True)
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=config.MODEL_CACHE_DIR,
                trust_remote_code=True
            )
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=self.torch_dtype,
                device_map=self.device_map,
                cache_dir=config.MODEL_CACHE_DIR,
                trust_remote_code=True
            )
            
            logger.info("Qwen3 model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading Qwen3 model: {e}")
            raise
    
    def generate_response(self, prompt: str, context: str = "", max_tokens: int = None) -> str:
        """Generate response using Qwen3 model"""
        try:
            if max_tokens is None:
                max_tokens = self.max_new_tokens
            
            # Prepare the full prompt with context
            if context:
                full_prompt = f"Context: {context}\n\nQuestion: {prompt}\n\nAnswer:"
            else:
                full_prompt = f"Question: {prompt}\n\nAnswer:"
            
            # Prepare messages for chat template
            messages = [
                {"role": "user", "content": full_prompt}
            ]
            
            # Apply chat template
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True
            )
            
            # Tokenize input
            model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
            
            # Generate response
            with logger.catch():
                generated_ids = self.model.generate(
                    **model_inputs,
                    max_new_tokens=max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode response
            output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
            
            # Parse thinking content if present
            try:
                # Look for thinking end token (</think>)
                thinking_end_token = self.tokenizer.encode("</think>", add_special_tokens=False)[0]
                if thinking_end_token in output_ids:
                    index = len(output_ids) - output_ids[::-1].index(thinking_end_token)
                    thinking_content = self.tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
                    content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
                else:
                    thinking_content = ""
                    content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
            except (ValueError, IndexError):
                thinking_content = ""
                content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
            
            # Log thinking content if present
            if thinking_content:
                logger.debug(f"Thinking content: {thinking_content}")
            
            return content
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"Error generating response: {str(e)}"
    
    def generate_analysis(self, query: str, search_results: List[Dict[str, Any]]) -> str:
        """Generate analysis based on search results"""
        try:
            # Format search results
            formatted_results = []
            for result in search_results:
                formatted_results.append(
                    f"Source: {result.get('source_file', 'Unknown')}\n"
                    f"Page: {result.get('page_number', 'N/A')}\n"
                    f"Content: {result.get('content', '')[:500]}...\n"
                    f"Relevance: {result.get('relevance_score', 0):.2f}\n"
                    f"---"
                )
            
            context = "\n".join(formatted_results)
            
            # Generate analysis
            analysis_prompt = f"""
Based on the following search results, provide a comprehensive analysis and answer to the query: "{query}"

Please:
1. Summarize the key information found
2. Identify the most relevant sources
3. Provide a detailed answer based on the evidence
4. Include page references when available
5. If information is incomplete, mention what additional information would be helpful

Search Results:
{context}
"""
            
            return self.generate_response(analysis_prompt, max_tokens=1024)
            
        except Exception as e:
            logger.error(f"Error generating analysis: {e}")
            return f"Error generating analysis: {str(e)}"
    
    def generate_summary(self, content: str, max_length: int = 200) -> str:
        """Generate summary of content"""
        try:
            prompt = f"Please provide a concise summary of the following content in no more than {max_length} words:\n\n{content}"
            return self.generate_response(prompt, max_tokens=300)
            
        except Exception as e:
            logger.error(f"Error generating summary: {e}")
            return f"Error generating summary: {str(e)}"
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            "model_name": self.model_name,
            "device_map": self.device_map,
            "torch_dtype": self.torch_dtype,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "cache_dir": config.MODEL_CACHE_DIR
        }
