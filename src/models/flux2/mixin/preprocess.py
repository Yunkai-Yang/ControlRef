import torch
from torch.nn.utils.rnn import pad_sequence


class PreprocessMixin:
    @staticmethod
    def create_coordinate_grid(size, start=None, device=None):
        if start is None:
            start = (0 for _ in size)

        axes = [torch.arange(x0, x0 + span, dtype=torch.int32, device=device) for x0, span in zip(start, size)]
        grids = torch.meshgrid(axes, indexing="ij")
        return torch.stack(grids, dim=-1)


    @staticmethod
    def pack_latents(latents):
        BS, _, H_tokens, W_tokens = latents.shape

        latents = latents.permute(0, 2, 3, 1).reshape(BS, H_tokens * W_tokens, -1)
        return latents, (H_tokens, W_tokens)


    @staticmethod
    def unpack(
        latents,
        H_tokens,
        W_tokens,
        latent_channels,
    ): # [BS, H_tokens * W_tokens, C] -> [BS, C, H_tokens, W_tokens]
        latents = latents.permute(0, 2, 1)
        return latents.reshape(-1, latent_channels, H_tokens, W_tokens)


    def process_cond_ref(
        self,
        latents: torch.Tensor,
    ):
        _, H_tokens, W_tokens = latents.shape
        seq_len = H_tokens * W_tokens

        latents = latents.permute(1, 2, 0).reshape(seq_len, -1)
        return latents, seq_len


    def _preprocess_latents(
        self,
        image_latents,
        prompt_embeds,
        device,
        ref_info = None,
        t_scale: int = 10,
    ):  
        BS, txt_seq_len = prompt_embeds.shape[:2]
        
        txt_pos_ids = self.create_coordinate_grid(
            size=(1, 1, 1, txt_seq_len),
            start=(0, 0, 0, 0),
            device=device,
        ).flatten(0, 3)

        image_latents, (H_tokens, W_tokens) = self.pack_latents(image_latents)
        image_pos_ids = self.create_coordinate_grid(
            size=(1, H_tokens, W_tokens, 1),
            start=(0, 0, 0, 0),
            device=device,
        ).flatten(0, 3)
        image_seq_len = H_tokens * W_tokens
        RoPE_embeds = self.rope_embedder(
            torch.cat([image_pos_ids, txt_pos_ids], dim=0)
        )

        if ref_info is not None:
            ref_token_lens = ref_info["ref_tokens"]
            cond_out_dict = {
                "layout_pos_id": [],
                "ref_pos_id": [],
                "region_txt_emb": [],
                "bbox_emb": [],
                "ref_seqlens": ref_token_lens,
                "ref_pad_mask": [],
                "ref_image": [],
            }
            bbox_list = ref_info["bbox"]
            region_txt_list = ref_info["region_txt"]
            instance_list = ref_info["ref"]
            drop_index_list = ref_info["drop_index"]
            ref_pos_id_list = ref_info["ref_pos_id"]

            cond_indices_list = ref_info["indices"]
            max_len_layout = 0
            region_txt_lens = []
            region_txt_sum_lens = []
            for ith_region_txt in region_txt_list:
                region_txt_len = [
                    emb.shape[0] for emb in ith_region_txt
                ]
                sum_len = sum(region_txt_len)
                max_len_layout = max(max_len_layout, sum_len)
                region_txt_lens.append(torch.as_tensor(region_txt_len, device=device))
                region_txt_sum_lens.append(sum_len)
            
            cond_out_dict["layout_seqlens"] = region_txt_sum_lens
            max_ref_tokens = max(ref_token_lens)

            max_seq_len = max_len_layout + max_ref_tokens + image_seq_len + txt_seq_len
            # Global Semantic Control
            gsc_mask = torch.zeros(
                (BS, max_seq_len, max_seq_len),
                dtype=torch.bool, device=device
            )


            for i in range(BS):
                ith_region_txt_len = region_txt_lens[i]
                ith_bbox = bbox_list[i]
                ith_region_txt = region_txt_list[i]
                instances = instance_list[i]
                # free_indices = free_indices_list[i]
                cond_indices = cond_indices_list[i]
                num_layout_embed = ith_bbox.shape[0]
                ex_num_layout_embed = region_txt_sum_lens[i]
                drop_indexs = drop_index_list[i]
                ref_pos_ids = ref_pos_id_list[i]

                cond_pos_id_list = []
                cond_seq_lens = []
                cond_image_list = []
                results = []
                tmp_ref_ids = []

                ref_idx = 0
                drop_idx = 0
                num_refs = len(instances) + len(drop_indexs)

                for r_idx in range(num_refs):
                    if drop_idx < len(drop_indexs) and r_idx == drop_indexs[drop_idx]:
                        results.append(None)
                        tmp_ref_ids.append(None)
                        drop_idx += 1
                    else:
                        results.append(instances[ref_idx])
                        tmp_ref_ids.append(ref_pos_ids[ref_idx])
                        ref_idx += 1

                for jth, (instance, ref_pos_id) in enumerate(zip(results, tmp_ref_ids)):
                    if instance is None:
                        cond_seq_lens.append(0)
                    else:
                        cond_image, cond_seq_len = self.process_cond_ref(instance)
                        t_offset = t_scale + t_scale * jth
                        cond_pos_ids = torch.cat(
                            [
                                torch.full((len(ref_pos_id), 1), t_offset, dtype=torch.int32, device=device),
                                ref_pos_id,
                                torch.full((len(ref_pos_id), 1), 0, dtype=torch.int32, device=device),
                            ],
                            dim=-1,
                        )
                        cond_seq_lens.append(cond_seq_len)
                        cond_pos_id_list.append(cond_pos_ids)
                        cond_image_list.append(cond_image)

                center_x = (ith_bbox[:, 0] + ith_bbox[:, 2]) * W_tokens
                center_y = (ith_bbox[:, 1] + ith_bbox[:, 3]) * H_tokens
                layout_centers = (torch.stack(
                    [center_y, center_x], dim=1
                ) / 2).int()
                bbox_ids = torch.cat(
                    [
                        torch.arange(t_scale, t_scale * (num_layout_embed + 1), t_scale, device=device).unsqueeze(1),
                        layout_centers,
                    ],
                    dim=-1,)
                bbox_ids = torch.repeat_interleave(bbox_ids, ith_region_txt_len, dim=0)
                bbox_ids_L_dim = torch.cat(
                    [
                        torch.arange(bbox_len, device=device)
                        for bbox_len in ith_region_txt_len
                    ]).unsqueeze(1)
                bbox_ids = torch.cat([bbox_ids, bbox_ids_L_dim], dim=-1)
                cond_out_dict["layout_pos_id"].append(bbox_ids)
                ith_bbox = torch.repeat_interleave(ith_bbox, ith_region_txt_len, dim=0)
                ith_region_txt = torch.cat(ith_region_txt, dim=0)

                ref_offset = image_seq_len + txt_seq_len
                layout_offset = ref_offset + max_ref_tokens

                # Ref Padding Attn Mask
                gsc_mask[
                    i, ref_offset+ref_token_lens[i]: layout_offset, ref_offset+ref_token_lens[i]: layout_offset
                ] = True

                gsc_mask[i, :ref_offset, :ref_offset] = True

                for c_id, (ref_len, layout_len) in enumerate(zip(cond_seq_lens, ith_region_txt_len)):
                    cond_indice = cond_indices[c_id]

                    gsc_mask[i, ref_offset: ref_offset + ref_len, ref_offset: ref_offset + ref_len] = True
                    gsc_mask[i, cond_indice, ref_offset: ref_offset + ref_len] = True
                    gsc_mask[i, cond_indice, layout_offset: layout_offset + layout_len] = True
                    gsc_mask[i, ref_offset: ref_offset + ref_len, layout_offset: layout_offset + layout_len] = True

                    layout_offset += layout_len
                    ref_offset += ref_len

                layout_st_poi = image_seq_len + txt_seq_len + max_ref_tokens
                gsc_mask[i, layout_st_poi: layout_offset, :image_seq_len + txt_seq_len] = True
                gsc_mask[i, layout_st_poi: layout_offset, layout_st_poi: layout_offset] = True

                # Layout Padding Attn Mask
                gsc_mask[i, layout_offset:, layout_offset: ] = True
                
                cond_out_dict["bbox_emb"].append(ith_bbox)
                cond_out_dict["region_txt_emb"].append(ith_region_txt)
                cond_out_dict["ref_image"].append(torch.cat(cond_image_list, dim=0))
                cond_out_dict["ref_pos_id"].append(torch.cat(cond_pos_id_list, dim=0))
            
            cond_out_dict["gsc_mask"] = gsc_mask
            
            layout_pos_id = cond_out_dict["layout_pos_id"]
            layout_RoPE_embeds = list(
                self.rope_embedder(torch.cat(layout_pos_id, dim=0)).split(cond_out_dict["layout_seqlens"], dim=0)
            )
            layout_RoPE_embeds = pad_sequence(layout_RoPE_embeds, batch_first=True, padding_value=0.0)
            
            ref_pos_ids = cond_out_dict["ref_pos_id"]
            ref_RoPE_embeds = list(
                self.rope_embedder(
                    torch.cat(ref_pos_ids, dim=0)
                ).split(cond_out_dict["ref_seqlens"], dim=0)
            )
            ref_RoPE_embeds = pad_sequence(ref_RoPE_embeds, batch_first=True, padding_value=0.0)

            RoPE_embeds = torch.cat(
                [RoPE_embeds.unsqueeze(0).repeat(BS, 1, 1), ref_RoPE_embeds, layout_RoPE_embeds],
                dim=1,
            )
            
            del cond_out_dict["ref_pos_id"], cond_out_dict["layout_pos_id"]
        else:
            cond_out_dict = None
    
        return (
            image_latents,
            prompt_embeds,
            RoPE_embeds,
            cond_out_dict,
        )