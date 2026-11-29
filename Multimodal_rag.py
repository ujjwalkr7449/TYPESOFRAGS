"""              ┌── Text
                 ├── Images
Documents ───────┼── Tables
                 ├── PDFs
                 └── Charts
                       ↓
                Multimodal Retrieval
                       ↓
                    Multimodal LLM
                    
                    
                    
Text → Embedding → Vector DB              """
text_chunks = extract_text(pdf)
tables = extract_tables(pdf)
images = extract_images(pdf)