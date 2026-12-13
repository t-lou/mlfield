You're basically describing the two major eras of modern SSL:

1. Self-training / pseudo-labeling (train → predict unlabeled → keep confident samples → retrain)
2. Consistency + teacher-student learning (teacher provides targets, student learns invariances, teacher updated via EMA)

The interesting thing is that modern SSL did not replace pseudo-labeling. Most successful methods actually combine:

- pseudo-labeling
- consistency regularization
- teacher-student training
- strong augmentation

This convergence is what led to methods like FixMatch and later influenced self-supervised methods such as DINO.

1. Classical era: Self-Training (1990s → ~2015)

The oldest SSL idea:

```
Train on labeled data

Predict unlabeled data

Keep only confident predictions

Add them to training set

Repeat
```

Vanilla Paper

Pseudo-Label (Lee, 2013)

Pseudo-Label : The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks

Core idea:

```
ŷ = argmax p(y|x)

if confidence > threshold:
    use ŷ as ground truth
```


This is exactly what you learned first.

Advantages
simple
scalable
production friendly
Problems

Error accumulation:

```
wrong pseudo label
    →
retrain
    →
more wrong labels
    →
collapse
```


This became the dominant challenge for SSL for years.

2. Consistency Regularization Era (2015-2019)

Researchers realized:

Instead of trusting hard pseudo labels immediately,

train the model to produce consistent predictions under perturbations.

Idea:

image
   ↓

augment differently

f(x)
f(T(x))

should match


This is often called the cluster assumption:

points in the same semantic cluster should have similar predictions.

Π-Model (2016)

Paper:

Temporal Ensembling and the Π-Model (Laine & Aila)

Idea:

```
same network

two noisy passes

prediction1 ≈ prediction2
```

Loss:

```
L = supervised + consistency
```


Major breakthrough:

unlabeled samples participate continuously.

No need to commit to hard pseudo-labels.

Temporal Ensembling (2016)

Improvement over Π-model.

Instead of matching instantaneous predictions:

```
historical average prediction
```


is used as target.

More stable.

However:

memory expensive
awkward for huge datasets

This led directly to Mean Teacher.

3. Teacher-Student SSL (2017-2020)
Mean Teacher (2017)

Paper:

Mean Teachers are Better Role Models

This is probably the most important SSL paper before FixMatch.

Idea:

```
teacher = EMA(student)
```


Instead of averaging predictions:

```
teacher weights
=
EMA(student weights)
```


Teacher target:

```
teacher(x)
```


Student learns:

```
student(aug(x))
```


Consistency loss:

```
student ≈ teacher
```


Teacher update:

```
θ_teacher
=
m θ_teacher
+
(1-m) θ_student
```


exactly the EMA update still used everywhere.

Why Mean Teacher mattered

It introduced the recipe:

```
Teacher
    generates stable targets

Student
    learns from noisy views

Teacher updated by EMA
```


This framework later appears almost unchanged in:

- BYOL
- DINO
- iBOT
- Data2Vec
- many SSL methods

4. Strong Consistency Methods (2019-2021)

Researchers discovered:

Weak augmentations were limiting SSL.

The key trick became:

```
Teacher:
weak augmentation

Student:
strong augmentation
```

UDA (2020)

Paper:

Unsupervised Data Augmentation

Idea:

```
weak image
   →
pseudo label

strong augmentation
   →
match pseudo label
```


Introduced:

RandAugment
stronger consistency training

Huge practical improvement.

ReMixMatch (2020)

Paper:

ReMixMatch

Added:

distribution alignment
augmentation anchoring
MixUp

Very strong benchmark results.

But complicated.

Production teams often disliked it because:

```
many moving parts
```

5. FixMatch Revolution (2020)

Paper:

FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence

Arguably the most influential SSL paper.

It showed:

Almost everything can be reduced to pseudo-labeling + consistency.

Algorithm:

Step 1

Teacher prediction on weak augmentation

```
p = model(weak(x))
```

Step 2

Keep only confident sample

```
max(p) > τ
```

Step 3

Pseudo-label

```
ŷ = argmax(p)
```

Step 4

Student prediction

```
model(strong(x))
```

Step 5

Cross entropy

```
CE(student,strong, ŷ)
```


Why it won:

simple
stable
easy scaling
few hyperparameters

Many production SSL systems still use a FixMatch-style recipe.

If somebody says

"production SSL"

there is a very good chance the implementation looks more like FixMatch than an academic benchmark method.

6. Self-Supervised Meets Teacher-Student (2020+)

Now we come to the DINO family you mentioned.

This is where SSL and self-supervised learning start to merge.

Note:

```
semi-supervised
≠
self-supervised
```


but the techniques became similar.

BYOL (2020)

Paper:

Bootstrap Your Own Latent

Surprising result:

No negatives.

Architecture:

```
online network
student

target network
EMA teacher
```


Student predicts teacher features.

Teacher:

```
EMA(student)
```


again Mean Teacher appears.

DINO (2021)

Paper:

Emerging Properties in Self-Supervised Vision Transformers

Key insight:

Teacher produces soft targets.

```
teacher view
      ↓
 soft distribution

student view
      ↓
 match distribution
```


Teacher:

```
EMA(student)
```


exactly the Mean Teacher idea.

Why DINO was important

Not because it solved SSL.

Because it demonstrated:

```
EMA teacher
+
multi-view consistency
+
representation learning
```


works extremely well.

Many later SSL methods essentially migrated this machinery.

7. Recent Production Winners

For actual industrial datasets, the strongest families are usually:

A. FixMatch-style

Good when:

- classification
- limited labels
- large unlabeled pool

Examples:

- FixMatch
- FlexMatch
- FreeMatch
- SoftMatch

B. Teacher-Student EMA

Good when:

- detection
- segmentation
- medical imaging

Examples:

- Mean Teacher
- Unbiased Teacher
- Soft Teacher

Object detection teams commonly use these.

C. Pretrain + Small SSL Fine-Tune

Increasingly dominant.

```
DINOv2
or CLIP
or SigLIP

↓

few labels

↓

pseudo-label refinement
```


Often better than pure SSL from scratch.

Important Follow-Ups
FlexMatch (2021)

Problem:

One fixed confidence threshold.

Solution:

Class-wise adaptive thresholds.

Often outperforms FixMatch.

SoftMatch (2023)

Instead of:

```
accept / reject
```


hard thresholding,

use:

```
soft confidence weighting
```


More robust on noisy datasets.

FreeMatch (2023)

Learns thresholds automatically.

Less hyperparameter tuning.

Very attractive in production.

Soft Teacher (2021)

For object detection.

Teacher generates:

```
bounding boxes
+
confidence
```


Student learns them.

One of the most practical SSL detection frameworks.

What Is Actually Used in Production?

If I had to rank by practical impact:

Method Family	Production Value
Pseudo-labeling	Very high
FixMatch	Very high
Mean Teacher	Very high
Soft Teacher	Very high
FlexMatch	High
FreeMatch	High
ReMixMatch	Medium
Temporal Ensembling	Low today
Π-model	Historical
Current SOTA Directions Worth Trying (2024-2026)

These are the directions I would personally invest in today.

1. Foundation model + SSL adaptation
```
DINOv2
CLIP
SigLIP

+
pseudo labels
```


This is beating many classical SSL pipelines.

Probably the most important practical trend.

2. Representation-level SSL

Instead of learning labels:

```
teacher features
→
student features
```


DINO-style objectives.

More robust to label noise.

3. Semi-Supervised Active Learning
```
small labeled set

SSL

query uncertain samples
```


Very strong cost/performance tradeoff.

4. Open-Vocabulary SSL

Using:

- CLIP
- SigLIP
- vision-language models

to generate initial pseudo labels.

Huge industry interest.

5. Multi-Teacher Distillation
```
CLIP teacher
+
DINO teacher
+
task teacher
```


ensemble pseudo-labeling.

Increasingly common in large-scale systems.

6. SSL for Dense Prediction

Fast-growing area:

- segmentation
- detection
- medical imaging
- autonomous driving

Key papers:

- Unbiased Teacher
- Soft Teacher
- DenseTeacher
- Mental Model

The whole evolution can be summarized as:

```
Pseudo Label
      │
      ▼

Consistency Learning
      │
      ▼

Mean Teacher
(EMA teacher)
      │
      ▼

FixMatch
(pseudo label +
 consistency +
 confidence)
      │
      ▼

BYOL / DINO
(teacher-student
 representation learning)
      │
      ▼

Foundation Models
+
Pseudo Labels
+
Teacher Distillation
```


If you're building a system today, my default baseline would be:

```
DINOv2 / SigLIP backbone
        +
FixMatch or FreeMatch
        +
EMA teacher
        +
active labeling loop
```


That's much closer to what strong industrial teams deploy today than starting from the older ReMixMatch/Temporal-Ensembling generation.