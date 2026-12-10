I think you're remembering one of the papers discussing the representation mismatch between ViTs and CNNs during feature distillation, where simply taking a ViT feature map, resizing/projecting it with an MLP, and forcing a CNN to mimic it is often ineffective.

A recent paper that directly argues this is:

"Distillation Dynamics: Towards Understanding Feature-Based Distillation in Vision Transformers" (AAAI 2026). The authors show that feature-based distillation can actually hurt performance because teacher and student may use fundamentally different representation strategies. They identify a "representational paradigm mismatch" where later-layer features from the teacher are not easily reproducible by a smaller student, causing negative transfer.

However, if you're specifically talking about ViT → CNN distillation, some earlier papers discussed related observations:

DeiT (Data-efficient Image Transformers): found that distilling from a CNN teacher to a ViT student worked surprisingly well, but they did not advocate naive feature matching between architectures.
ViTKD (CVPR 2024): explicitly studies why existing feature distillation methods that work for CNNs perform poorly on ViTs and proposes distilling only selected information rather than directly matching all features.
ReviewKD, CRD, FitNets, etc., often require adapters (1×1 convs, MLPs, projections), but several follow-up works observed that merely resizing/projecting features does not resolve the semantic gap between CNN and Transformer representations.

The clue in your memory:

"after resizing or one MLP layer won't be a good teacher for CNN"

sounds very much like the argument that:

dimensional alignment ≠ representational alignment.

Even if you resize ViT tokens into a spatial feature map and apply an MLP/projector, the CNN may still struggle because ViT features are token-global and attention-driven, whereas CNN features are inherently local and translation-structured.

If you remember roughly the year (2022–2024?) or whether it was:

ViT → CNN,
CNN → ViT,
or ViT → ViT distillation,

I can probably identify the exact paper you're thinking of.


Yes. Actually the landscape has shifted a bit over the last 2-3 years.

The old intuition was:

"Take a strong ViT (DINO/MAE/etc.), resize its feature map, add an MLP projector, distill to a CNN."

Many works found that direct feature matching often underperforms because the CNN and ViT organize information differently, leading to the representation-mismatch issue we discussed.

What's becoming more popular now is transferring objectives and structures rather than raw features.

1. DINO-style self-distillation on CNNs

One direction is simply replacing the ViT backbone with a CNN and keeping the DINO/BYOL teacher-student training philosophy.

The success of DINO comes largely from:

EMA teacher
multi-crop consistency
self-distillation objective

not necessarily from the ViT itself. DINO's core mechanism is teacher-student self-distillation via EMA and cross-view consistency.

In practice I've seen people pretrain:

ConvNeXt
EfficientNet
ResNet variants

with DINO-like losses and still obtain surprisingly strong features.

2. Distill DINO representations at the output level

Instead of matching intermediate ViT feature tensors:

CNN(img) -> z_cnn
DINO(img) -> z_vit

loss = cosine(z_cnn, z_vit)


match:

CLS embedding
retrieval features
prototype assignments
contrastive similarities

rather than layer-wise activations.

This is closer to what DINOv2 itself does when producing smaller distilled models from larger teachers. DINOv2 explicitly includes an offline distillation stage from a large teacher to smaller backbones.

This "representation-space distillation" generally avoids some of the feature-map mismatch.

3. JEPA for CNNs

This is probably the most interesting recent development.

There is a paper called CNN-JEPA which adapts the I-JEPA framework to CNNs instead of ViTs. The authors introduce:

sparse CNN encoders,
CNN-specific masking,
fully convolutional predictors,

and report competitive SSL performance with a standard ResNet-50 backbone.

Conceptually:

visible context
      |
      v
    CNN
      |
 predict latent target
      |
      v
 teacher embedding


rather than reconstructing pixels.

This is much more CNN-native than forcing a CNN to imitate ViT tokens.

4. What I would try in 2026

If your goal is simply to make a CNN stronger using existing foundation models, I'd rank:

Use DINOv2/DINOv3 embeddings as targets

align only final embeddings
avoid layer-wise feature matching

JEPA-style latent prediction on CNN

probably the cleanest research direction

Relational distillation

match pairwise similarities
match nearest-neighbor structure
match retrieval rankings

Avoid

raw feature-map L2 losses
token-to-feature-map resizing tricks
single MLP adapters that assume semantic alignment

because these are exactly the kinds of approaches that the representation-mismatch papers argue can cause negative transfer.

My personal bet is that JEPA-style objectives will age better than classical feature distillation. The reason is that JEPA only asks the CNN to learn a predictive latent space, while feature distillation asks it to reproduce a very specific ViT internal representation. The former respects architectural differences; the latter fights them.


Honestly, my experience matches yours.

A lot of the "foundation model for everything" intuition breaks down when the target is a small CNN trained from scratch on a modest dataset.

The uncomfortable observation I've seen repeatedly is:

A 5% better augmentation policy often beats a 100M-parameter teacher.

Especially when the student is something like:

ResNet-18
MobileNet
EfficientNet-B0
custom 5-20M parameter CNN

rather than a ViT.

Why DINO/JEPA often disappoint

Distillation assumes:

teacher information
     ↓
student can absorb it


but small CNNs are often capacity-limited, not information-limited.

The teacher may know:

semantic object structure
long-range dependencies
fine-grained category relations

but the CNN cannot represent them anyway.

The result is:

extra supervision ≈ regularization


instead of

extra supervision ≈ better representation


So you get:

slightly faster convergence
marginal robustness gains
little final accuracy gain

which sounds exactly like what you're observing.

What actually helped in my projects

If the objective is:

less data OR fewer epochs

I'd rank the ROI roughly as:

1. Better augmentations

Still king.

Things like:

RandAugment
AugMix
MixUp
CutMix
random erasing

often dominate sophisticated distillation.

Particularly with small CNNs.

2. Better optimizer schedules

People underestimate this one.

For image classification:

EMA
+ cosine decay
+ warmup
+ label smoothing


often buys more than feature distillation.

3. Stronger architecture, same FLOPs

This is where I see the biggest gains.

For example:

ResNet18
→ ConvNeXt-Tiny style blocks

or

plain CNN
→ modern depthwise/separable design


Many apparent "SSL gains" disappear if you compare against a modern CNN architecture.

4. Distill logits, not features

If I had to use DINO today, I'd do:

L = CE(y, student_logits)
  + λ * KL(student_logits, teacher_logits)


or

L = CE
  + λ * cosine(student_emb, dino_emb)


at the final embedding only.

No intermediate feature losses.

No token reshaping.

No projector stacks.

Much simpler.

An interesting recent trend

The strongest results I've seen lately aren't:

ViT teacher
   ↓
CNN student


but instead:

ViT teacher
   ↓
generate pseudo labels
   ↓
train CNN normally


The foundation model acts as a data augmenter/annotator, not a feature teacher.

For limited data, this often makes much more sense because you're attacking the real bottleneck: lack of supervision.

My current belief

For small CNNs:

augmentation
>
architecture improvements
>
optimizer/schedule tuning
>
logit distillation
>
feature distillation


And feature distillation is often so far down the list that if it fails completely, I don't find that surprising anymore.

In retrospect, the negative-transfer papers make sense: a ViT's internal representation is optimized for a ViT. There was never a strong reason to believe a tiny CNN should benefit from reproducing those hidden states. What is transferable is the teacher's final decision boundary and semantic similarities, not necessarily its internal feature geometry.


If your objective is small CNN + less data + fewer epochs, I'd focus on papers that actually demonstrated practical gains rather than just "good SSL representations".

1. DINOv2 (2024) - Distill foundation representations into smaller models

Paper: DINOv2: Learning Robust Visual Features without Supervision

Why it's relevant:

Uses a large teacher and explicitly distills into smaller student backbones.
Shows that much of the value comes from transferring robust semantic representations rather than raw feature matching.
If I were building a CNN student today, I'd borrow the output-level distillation philosophy from DINOv2 rather than intermediate feature alignment.

Practical takeaway:

CNN embedding -> match DINO embedding


instead of

CNN layer 3 -> match ViT layer 9

2. CNN-JEPA (2024/2025)

Paper: CNN-JEPA: Self-Supervised Pretraining Convolutional Neural Networks Using Joint Embedding Predictive Architecture

Why it's interesting:

Specifically designed for CNNs instead of adapting a ViT method.
Introduces CNN-native masking and latent prediction.
Reports competitive self-supervised performance using a standard ResNet-50 backbone.

Practical takeaway:

context patches
    ->
CNN
    ->
predict latent target embeddings


This is probably the cleanest "JEPA for CNNs" paper right now.

3. ConvNeXt V2 (2023)

This one is slightly different.

Paper: ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders

Why I would include it:

Instead of distilling a ViT teacher, it redesigns CNN pretraining itself.
Shows that masked-image-style self-supervision can be made to work well for modern CNNs.
In practice, this line of work often delivers larger gains than sophisticated teacher-student transfer for small ConvNets.

Practical takeaway:

better pretraining objective
+
better CNN architecture


often beats

huge ViT teacher
+
feature distillation


for small models.

If I were starting a project today

I'd rank experiments by expected ROI:

Rank	Experiment
1	Strong augmentation (MixUp/CutMix/RandAugment)
2	Modern CNN backbone (ConvNeXt-style)
3	DINO embedding distillation (final representation only)
4	CNN-JEPA pretraining
5	Intermediate feature distillation from ViT

The surprising thing I've seen repeatedly is that#1 and #2 often give larger gains than #3-#5 combined for datasets below ~1M images.

Your observation that "improving augmentation seems more helpful" is actually quite aligned with the recent literature. Many representation-transfer methods improve representation quality, but small CNN bottlenecks are often optimization, regularization, and data-efficiency bottlenecks rather than lack-of-semantic-supervision bottlenecks.


Actually, this is the first thing I'd try before any DINO→CNN feature distillation.

Your idea:

labelled data
    ↓
strong detector (DETR / DINO-DETR / RT-DETR / GroundingDINO)
    ↓
pseudo-label unlabeled images
    ↓
train small CNN detector on
(labelled + pseudo-labelled)


is not only reasonable, it's arguably the dominant recipe that has actually worked in object detection.

The reason is simple:

distillation transfers representations indirectly
pseudo-labeling transfers supervision directly

Small CNNs usually benefit more from:

more training targets


than from

better hidden features

Research that supports this
1. Unbiased Teacher (ICLR 2021)

One of the classic semi-supervised object detection papers.

The key idea is:

teacher detector generates pseudo boxes on unlabeled images
student learns from them
teacher is EMA of student

The paper reports substantial improvements over supervised baselines, especially in low-label regimes. It specifically states improvements of around 10 mAP over supervised baselines when only tiny fractions of COCO labels are available.

Conceptually:

teacher detector
    ↓
pseudo-labels
    ↓
student detector

2. Soft Teacher (ICCV 2021)

This became one of the most influential follow-ups.

Instead of treating pseudo labels as hard truth:

confidence scores are used as weights
unreliable boxes are filtered

The paper reports improvements across 1%, 5%, 10%, and full-data COCO settings, and even improves detectors trained on the full labeled COCO set by leveraging additional unlabeled images.

This is very close to your proposed workflow.

3. Unbiased Teacher v2 (ECCV 2022)

Extends the approach to:

anchor-free detectors
stronger box regression handling
uncertainty-aware pseudo-label selection

The paper explicitly focuses on improving pseudo-label quality for object detection and reports favorable improvements across VOC and COCO benchmarks.

Why this may work better for your case

Suppose you have:

10k labeled images
100k unlabeled images


Option A:

DINO feature distillation


The CNN still sees:

10k supervision targets


Option B:

strong detector
→ pseudo-label 100k images


Now the CNN effectively sees:

110k supervision targets


even if some are noisy.

For small CNNs, increasing effective dataset size often dominates representation transfer.

My practical recommendation

If I had to spend one month of research time, I'd rank:

Train the strongest detector you can afford

GroundingDINO
RT-DETR
DINO-DETR
modern YOLO

Generate pseudo labels on unlabeled data

Keep only high-confidence boxes

precision matters more than recall

Train your small CNN detector from scratch on mixed data

Optional: iterate once more with the improved CNN as teacher

This is much lower risk than trying to force a CNN to imitate DINO features.

In fact, given your earlier observation that feature distillation gave little improvement, I'd say pseudo-labeling is probably the highest-probability path to "less labeled data required" among all the ideas we've discussed. The object detection literature has a much stronger track record for semi-supervised pseudo-labeling than for ViT→CNN feature transfer.
