class LoraHookMixin:
    @staticmethod
    def _get_layout_branch_lora_modules(transformer):
        lora_modules = []
        for i in range(len(transformer.transformer_blocks)):
            lora_modules.append(f"transformer_blocks.{i}.attn.add_q_proj")
            lora_modules.append(f"transformer_blocks.{i}.attn.add_k_proj")
            lora_modules.append(f"transformer_blocks.{i}.attn.add_v_proj")
            lora_modules.append(f"transformer_blocks.{i}.attn.to_add_out")

            lora_modules.append(f"transformer_blocks.{i}.ff_context.net.2")
        
        return lora_modules

    @staticmethod
    def _get_ref_branch_lora_modules(transformer):
        lora_modules = []
        for i in range(len(transformer.transformer_blocks)):
            lora_modules.append(f"transformer_blocks.{i}.attn.to_q")
            lora_modules.append(f"transformer_blocks.{i}.attn.to_k")
            lora_modules.append(f"transformer_blocks.{i}.attn.to_v")
            lora_modules.append(f"transformer_blocks.{i}.attn.to_out.0")

            lora_modules.append(f"transformer_blocks.{i}.ff.net.2")
        
        return lora_modules

    @staticmethod
    def _get_single_stream_lora_modules(transformer):
        lora_modules = []

        for i in range(len(transformer.single_transformer_blocks)):
            lora_modules.append(f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj")
            lora_modules.append(f"single_transformer_blocks.{i}.attn.to_out")
        
        return lora_modules