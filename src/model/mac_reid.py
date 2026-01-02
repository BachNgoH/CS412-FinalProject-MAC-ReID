"""
MAC-ReID: MLLM-Augmented Attribute-Consistent ReID Model.
Extends IRRA with attribute prediction and consistency loss.
"""
import torch
import torch.nn as nn
from collections import OrderedDict

from model import objectives
from model.attribute_objectives import (
    AttributeHeads,
    compute_attribute_loss,
    compute_attribute_consistency_loss,
    compute_attribute_accuracy
)
from .clip_model import Transformer, QuickGELU, LayerNorm, build_CLIP_from_openai_pretrained, convert_weights
from irra_datasets.rstpreid_augmented import ATTRIBUTE_NUM_CLASSES


class MACReID(nn.Module):
    """
    MAC-ReID: MLLM-Augmented Attribute-Consistent ReID.

    Extends IRRA with:
    - Attribute prediction heads for image and text
    - Attribute classification loss
    - Cross-modal attribute consistency loss
    """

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

        # ID classification head (from IRRA)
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

        # ========== MAC-ReID: Attribute heads ==========
        if 'attr' in args.loss_names:
            # Image attribute head
            self.image_attr_head = AttributeHeads(
                embed_dim=self.embed_dim,
                attribute_num_classes=ATTRIBUTE_NUM_CLASSES,
                dropout=getattr(args, 'attr_dropout', 0.1)
            )
            # Text attribute head
            self.text_attr_head = AttributeHeads(
                embed_dim=self.embed_dim,
                attribute_num_classes=ATTRIBUTE_NUM_CLASSES,
                dropout=getattr(args, 'attr_dropout', 0.1)
            )

        # Loss weights
        self.attr_loss_weight = getattr(args, 'attr_loss_weight', 1.0)
        self.attr_cons_weight = getattr(args, 'attr_cons_weight', 0.5)

    def _set_task(self):
        loss_names = self.args.loss_names
        self.current_task = [l.strip() for l in loss_names.split('+')]
        print(f'Training MAC-ReID with {self.current_task} tasks')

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
        x = self.base_model.encode_image(image)
        return x[:, 0, :].float()

    def encode_text(self, text):
        x = self.base_model.encode_text(text)
        return x[torch.arange(x.shape[0]), text.argmax(dim=-1)].float()

    def forward(self, batch):
        ret = dict()

        images = batch['images']
        caption_ids = batch['caption_ids']
        image_feats, text_feats = self.base_model(images, caption_ids)
        i_feats = image_feats[:, 0, :].float()
        t_feats = text_feats[torch.arange(text_feats.shape[0]), caption_ids.argmax(dim=-1)].float()

        logit_scale = self.logit_scale
        ret.update({'temperature': 1 / logit_scale})

        # ========== Standard IRRA losses ==========
        if 'itc' in self.current_task:
            ret.update({'itc_loss': objectives.compute_itc(i_feats, t_feats, logit_scale)})

        if 'sdm' in self.current_task:
            ret.update({'sdm_loss': objectives.compute_sdm(i_feats, t_feats, batch['pids'], logit_scale)})

        if 'cmpm' in self.current_task:
            ret.update({'cmpm_loss': objectives.compute_cmpm(i_feats, t_feats, batch['pids'])})

        if 'id' in self.current_task:
            image_logits = self.classifier(i_feats).float()
            text_logits = self.classifier(t_feats).float()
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
            x = self.cross_former(mlm_feats, image_feats, image_feats)
            x = self.mlm_head(x)
            scores = x.float().reshape(-1, self.args.vocab_size)
            mlm_labels = batch['mlm_labels'].reshape(-1)
            ret.update({
                'mlm_loss': objectives.compute_mlm(scores, mlm_labels) * self.args.mlm_loss_weight
            })
            pred = scores.max(1)[1]
            mlm_label_idx = torch.nonzero(mlm_labels)
            acc = (pred[mlm_label_idx] == mlm_labels[mlm_label_idx]).float().mean()
            ret.update({'mlm_acc': acc})

        # ========== MAC-ReID: Attribute losses ==========
        if 'attr' in self.current_task and 'attributes' in batch:
            # Get attribute predictions
            # Cast features to half for attribute heads (since model weights are half)
            image_attr_logits = self.image_attr_head(i_feats)
            text_attr_logits = self.text_attr_head(t_feats)

            # Cast logits back to float for loss computation
            image_attr_logits = {k: v.float() for k, v in image_attr_logits.items()}
            text_attr_logits = {k: v.float() for k, v in text_attr_logits.items()}

            # Get labels and confidence
            attr_labels = batch['attributes']  # Dict of {attr_name: (B,)}
            attr_confidence = batch.get('attr_confidence', None)

            # Attribute classification loss
            attr_cls_loss = compute_attribute_loss(
                image_attr_logits, text_attr_logits,
                attr_labels, attr_confidence
            )
            ret.update({'attr_cls_loss': attr_cls_loss * self.attr_loss_weight})

            # Attribute consistency loss (cross-modal)
            attr_cons_loss = compute_attribute_consistency_loss(
                image_attr_logits, text_attr_logits,
                attr_confidence
            )
            ret.update({'attr_cons_loss': attr_cons_loss * self.attr_cons_weight})

            # Compute accuracies for logging
            img_attr_acc = compute_attribute_accuracy(image_attr_logits, attr_labels)
            txt_attr_acc = compute_attribute_accuracy(text_attr_logits, attr_labels)

            # Average accuracy across attributes
            if img_attr_acc:
                ret.update({'img_attr_acc': sum(img_attr_acc.values()) / len(img_attr_acc)})
            if txt_attr_acc:
                ret.update({'txt_attr_acc': sum(txt_attr_acc.values()) / len(txt_attr_acc)})

        return ret


def build_mac_reid(args, num_classes=11003):
    """Build MAC-ReID model."""
    model = MACReID(args, num_classes)
    # convert_weights(model)
    return model
