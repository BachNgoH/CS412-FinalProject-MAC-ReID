"""
MAC-ReID Phase 1 & 2: SOTA Improvements
- Phase 1: Part-Guided Alignment (PGA) using horizontal stripes
- Phase 2: Soft Attribute Loss using Label Smoothing
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

from model import objectives
from model.attribute_objectives import (
    AttributeHeads,
    compute_attribute_consistency_loss,
    compute_attribute_accuracy
)
from .clip_model import build_CLIP_from_openai_pretrained, Transformer, QuickGELU, LayerNorm
from irra_datasets.rstpreid_augmented import ATTRIBUTE_NUM_CLASSES

def compute_soft_attribute_loss(image_attr_logits: dict, text_attr_logits: dict,
                                 attr_labels: dict, confidence: torch.Tensor = None, label_smoothing=0.1):
    """
    Compute attribute loss with Label Smoothing.
    """
    total_loss = 0.0
    num_attrs = 0

    for attr_name in image_attr_logits.keys():
        if attr_name not in attr_labels:
            continue

        labels_idx = attr_labels[attr_name].to(image_attr_logits[attr_name].device) # (B,)
        num_classes = image_attr_logits[attr_name].shape[-1]
        
        # Create smoothed labels
        # (B, C)
        # 1.0 -> 1.0 - epsilon
        # 0.0 -> epsilon / (C - 1)
        
        with torch.no_grad():
            one_hot = torch.zeros_like(image_attr_logits[attr_name]).scatter(1, labels_idx.unsqueeze(1), 1)
            smooth_labels = one_hot * (1.0 - label_smoothing) + (label_smoothing / (num_classes - 1))
            # Handle Ignore index usually? Here we assume unknown is a class.
            
        # KL Div Loss: input=log_prob, target=prob
        img_logits = image_attr_logits[attr_name]
        txt_logits = text_attr_logits[attr_name]
        
        img_log_probs = F.log_softmax(img_logits, dim=-1)
        txt_log_probs = F.log_softmax(txt_logits, dim=-1)
        
        # KL(smooth || pred) = sum(smooth * (log(smooth) - log(pred))) 
        # But CrossEntropy(pred, smooth) = -sum(smooth * log(pred)) is standard for soft labels.
        
        img_loss = -(smooth_labels * img_log_probs).sum(dim=-1)
        txt_loss = -(smooth_labels * txt_log_probs).sum(dim=-1)

        # Combine losses
        attr_loss = (img_loss + txt_loss) / 2

        # Apply confidence weighting if provided
        if confidence is not None:
            attr_loss = attr_loss * confidence

        total_loss += attr_loss.mean()
        num_attrs += 1

    return total_loss / max(num_attrs, 1)


class MACReIDPhase12(nn.Module):
    def __init__(self, args, num_classes=11003):
        super().__init__()
        self.args = args
        self.num_classes = num_classes
        self._set_task()

        # Build CLIP backbone
        self.base_model, base_cfg = build_CLIP_from_openai_pretrained(
            args.pretrain_choice, args.img_size, args.stride_size
        )
        self.embed_dim = base_cfg['embed_dim']

        # Use nn.Parameter so logit_scale moves to device with model
        self.logit_scale = nn.Parameter(torch.ones([]) * (1 / args.temperature), requires_grad=False)

        # Global ID classification head
        if 'id' in args.loss_names:
            self.classifier = nn.Linear(self.embed_dim, self.num_classes)
            nn.init.normal_(self.classifier.weight.data, std=0.001)
            nn.init.constant_(self.classifier.bias.data, val=0.0)
            
        # MLM components (from IRRA)
        if 'mlm' in args.loss_names:
            self.cross_attn = nn.MultiheadAttention(
                self.embed_dim,
                self.embed_dim // 64,
                batch_first=True
            )
            self.cross_modal_transformer = Transformer(
                width=self.embed_dim,
                layers=args.cmt_depth,
                heads=self.embed_dim // 64
            )
            scale = self.cross_modal_transformer.width ** -0.5

            self.ln_pre_t = LayerNorm(self.embed_dim)
            self.ln_pre_i = LayerNorm(self.embed_dim)
            self.ln_post = LayerNorm(self.embed_dim)

            proj_std = scale * ((2 * self.cross_modal_transformer.layers) ** -0.5)
            attn_std = scale
            fc_std = (2 * self.cross_modal_transformer.width) ** -0.5

            for block in self.cross_modal_transformer.resblocks:
                nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
                nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
                nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
                nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

            nn.init.normal_(self.cross_attn.in_proj_weight, std=attn_std)
            nn.init.normal_(self.cross_attn.out_proj.weight, std=proj_std)

            self.mlm_head = nn.Sequential(
                OrderedDict([
                    ('dense', nn.Linear(self.embed_dim, self.embed_dim)),
                    ('gelu', QuickGELU()),
                    ('ln', LayerNorm(self.embed_dim)),
                    ('fc', nn.Linear(self.embed_dim, args.vocab_size))
                ])
            )
            nn.init.normal_(self.mlm_head.dense.weight, std=fc_std)
            nn.init.normal_(self.mlm_head.fc.weight, std=proj_std)

        # Phase 1: Attribute Heads
        if 'attr' in args.loss_names:
            self.image_attr_head = AttributeHeads(
                embed_dim=self.embed_dim,
                attribute_num_classes=ATTRIBUTE_NUM_CLASSES,
                dropout=getattr(args, 'attr_dropout', 0.1)
            )
            self.text_attr_head = AttributeHeads(
                embed_dim=self.embed_dim,
                attribute_num_classes=ATTRIBUTE_NUM_CLASSES,
                dropout=getattr(args, 'attr_dropout', 0.1)
            )

        # Loss weights
        self.attr_loss_weight = getattr(args, 'attr_loss_weight', 1.0)
        self.attr_cons_weight = getattr(args, 'attr_cons_weight', 0.5)
        self.mlm_loss_weight = getattr(args, 'mlm_loss_weight', 1.0)
        self.pga_weight = getattr(args, 'pga_weight', 0.5) 

    def _set_task(self):
        loss_names = self.args.loss_names
        self.current_task = [l.strip() for l in loss_names.split('+')]
        # Only print during training, not during inference/loading
        if hasattr(self.args, 'training') and self.args.training:
            print(f'Training MAC-ReID Phase 1+2 with {self.current_task} tasks')

    def cross_former(self, q, k, v):
        x = self.cross_attn(
            self.ln_pre_t(q),
            self.ln_pre_i(k),
            self.ln_pre_i(v),
            need_weights=False
        )[0]
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.cross_modal_transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_post(x)
        return x

    def encode_image(self, image):
        # Return global token for evaluation
        # Note: During training we calculate everything in forward
        x = self.base_model.encode_image(image)
        return x[:, 0, :].float()

    def encode_text(self, text):
        x = self.base_model.encode_text(text)
        return x[torch.arange(x.shape[0]), text.argmax(dim=-1)].float()

    
    def compute_fg_itc_loss(self, image_parts, text_tokens, caption_ids, logit_scale):
        # image_parts: [B, P, D]
        # text_tokens: [B, L, D]
        # caption_ids: [B, L]
        
        B, P, D = image_parts.shape
        L = text_tokens.shape[1]
        
        image_parts = F.normalize(image_parts, dim=-1)
        text_tokens = F.normalize(text_tokens, dim=-1)
        
        # Create mask for valid text tokens (exclude padding and EOT?)
        # EOT is at argmax. Padding is 0.
        # usually 49407 is Start/End? 
        # Tokenizer: <start> ... <end> <pad> <pad>
        # We want to match with ... (content words).
        # Let's just mask out padding (0).
        text_mask = (caption_ids != 0).float() # [B, L]
        
        score_matrix = torch.zeros(B, B, device=image_parts.device)
        
        for i in range(B): # Image i
            parts_i = image_parts[i] # [P, D]
            
            # Compute match with ALL text samples
            # sim: [B, L, D] @ [P, D]^T -> [B, L, P]
            sim_i_all_text = torch.einsum('bld,pd->blp', text_tokens, parts_i)
            
            # Masking padding tokens for each text j
            # text_mask: [B, L] -> [B, L, 1]
            mask_expanded = text_mask.unsqueeze(-1)
            sim_i_all_text = sim_i_all_text * mask_expanded + (1.0 - mask_expanded) * -1e9
            
            # Max over L (tokens) -> [B, P] ("Best word for each part")
            max_sim, _ = sim_i_all_text.max(dim=1)
            
            # Avg over P (parts) -> [B] ("Average quality of part matches")
            avg_sim = max_sim.mean(dim=1)
            
            score_matrix[i] = avg_sim
            
        logits = score_matrix * logit_scale
        labels = torch.arange(B, device=image_parts.device)
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.t(), labels)
        
        return (loss_i2t + loss_t2i) / 2

    def forward(self, batch):
        ret = dict()

        images = batch['images']
        caption_ids = batch['caption_ids']
        
        # --- Visual Backbone ---
        image_seq = self.base_model.visual(images) 
        i_feats_global = image_seq[:, 0, :].float()
        i_feats_patches = image_seq[:, 1:, :].float()
        
        # --- Text Backbone ---
        # Get full sequence [B, L, D]
        text_seq = self.base_model.encode_text(caption_ids).float()
        # Global Feature (EOT)
        t_feats_global = text_seq[torch.arange(text_seq.shape[0]), caption_ids.argmax(dim=-1)]

        logit_scale = self.logit_scale
        ret.update({'temperature': 1 / logit_scale})

        # ========== Standard Global Losses ==========
        if 'sdm' in self.current_task:
            ret.update({'sdm_loss': objectives.compute_sdm(i_feats_global, t_feats_global, batch['pids'], logit_scale)})

        if 'id' in self.current_task:
            image_logits = self.classifier(i_feats_global)
            text_logits = self.classifier(t_feats_global)
            ret.update({
                'id_loss': objectives.compute_id(image_logits, text_logits, batch['pids']) * self.args.id_loss_weight
            })
            image_pred = torch.argmax(image_logits, dim=1)
            text_pred = torch.argmax(text_logits, dim=1)
            ret.update({'img_acc': (image_pred == batch['pids']).float().mean()})
            ret.update({'txt_acc': (text_pred == batch['pids']).float().mean()})

        if 'mlm' in self.current_task:
            mlm_ids = batch['mlm_ids']
            mlm_feats = self.base_model.encode_text(mlm_ids)
            # Use global image features (or patches?) for cross attention. 
            # IRRA uses image_feats. Base MAC-ReID used image_feats (which was output of forward, presumably global+patches? No)
            # In MACReID.forward: image_feats, text_feats = self.base_model(images, caption_ids)
            # image_feats from CLIP is [B, L_i, D]. L_i = 197.
            # Here image_seq is [B, 197, D].
            
            x = self.cross_former(mlm_feats, image_seq, image_seq)
            x = self.mlm_head(x)
            scores = x.float().reshape(-1, self.args.vocab_size)
            mlm_labels = batch['mlm_labels'].reshape(-1)
            ret.update({
                'mlm_loss': objectives.compute_mlm(scores, mlm_labels) * self.mlm_loss_weight
            })
            pred = scores.max(1)[1]
            mlm_label_idx = torch.nonzero(mlm_labels)
            acc = (pred[mlm_label_idx] == mlm_labels[mlm_label_idx]).float().mean()
            ret.update({'mlm_acc': acc})

        # ========== Phase 1: Part-Guided Alignment & FG-CMA ==========
        # Split patches into 3 horizontal stripes (Head, Body, Legs)
        if 'id' in self.current_task or True: # Enable logic if we need parts
            B, N, D = i_feats_patches.shape
            i_feats_grid = i_feats_patches.reshape(B, 24, 8, D)
            
            splits = [8, 8, 8]
            curr = 0
            pga_loss = 0.0
            
            part_feats_list = []
            
            for i, split in enumerate(splits):
                # Avg pool patches in the stripe
                part_feat = i_feats_grid[:, curr:curr+split, :, :].mean(dim=(1,2)) # [B, D]
                part_feats_list.append(part_feat)
                curr += split
                
                # PGA Loss (ID Supervision)
                if 'id' in self.current_task:
                    part_logits = self.classifier(part_feat)
                    part_loss = nn.CrossEntropyLoss()(part_logits, batch['pids'])
                    pga_loss += part_loss
            
            if 'id' in self.current_task:
                ret.update({'pga_loss': (pga_loss / 3) * self.pga_weight})
                
            # FG-CMA (Fine-Grained Cross-Modal Alignment)
            # Alignment between Parts and Text Tokens
            # Needs 'fg_cma' in loss_names OR just run it if we are in this mode?
            # Let's add a flag or check args
             # Default weight 1.0 or use arg if exists
            fg_weight = getattr(self.args, 'fg_weight', 1.0)
            
            if fg_weight > 0 and 'attr' in self.current_task: # Just heuristic to enable
                 part_feats_tensor = torch.stack(part_feats_list, dim=1) # [B, 3, D]
                 fg_loss = self.compute_fg_itc_loss(part_feats_tensor, text_seq, caption_ids, logit_scale)
                 ret.update({'fg_loss': fg_loss * fg_weight})

        # ========== Phase 2: Soft/Hard Attribute Losses ==========
        if 'attr' in self.current_task and 'attributes' in batch:
            # Predict attributes from Global features
            image_attr_logits = self.image_attr_head(i_feats_global)
            text_attr_logits = self.text_attr_head(t_feats_global)

            image_attr_logits = {k: v.float() for k, v in image_attr_logits.items()}
            text_attr_logits = {k: v.float() for k, v in text_attr_logits.items()}

            attr_labels = batch['attributes']
            attr_confidence = batch.get('attr_confidence', None)

            if getattr(self.args, 'use_soft_attr', True):
                # Soft Attribute Loss (Label Smoothing) - Phase 2
                attr_cls_loss = compute_soft_attribute_loss(
                    image_attr_logits, text_attr_logits,
                    attr_labels, attr_confidence, 
                    label_smoothing=0.1
                )
            else:
                # Hard Attribute Loss - Baseline
                from model.attribute_objectives import compute_attribute_loss
                attr_cls_loss = compute_attribute_loss(
                    image_attr_logits, text_attr_logits,
                    attr_labels, attr_confidence
                )
            
            ret.update({'attr_cls_loss': attr_cls_loss * self.attr_loss_weight})

            # Consistency Loss
            attr_cons_loss = compute_attribute_consistency_loss(
                image_attr_logits, text_attr_logits,
                attr_confidence
            )
            ret.update({'attr_cons_loss': attr_cons_loss * self.attr_cons_weight})
            
            # Accuracies
            img_attr_acc = compute_attribute_accuracy(image_attr_logits, attr_labels)
            if img_attr_acc:
                ret.update({'img_attr_acc': sum(img_attr_acc.values()) / len(img_attr_acc)})

        return ret

def build_mac_reid_phase12(args, num_classes=11003):
    model = MACReIDPhase12(args, num_classes)
    return model
