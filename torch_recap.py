# import torch


# images = torch.randn(3, 3, 32, 32)
# # [batch_size, channels, height, width]


# """
# Strict Requirements for InputsTo use view(), two conditions must be met:Product Match: 
# The total number of elements (Volume) must remain identical. If you have 16 elements, you can view
# them as (4,4), (2,8), or (1,16), but not (5,3) because $5 \times 3 = 15$.Contiguity: The 
# tensor must be stored "contiguously" (in a single continuous block) in memory.If you have 
# just performed a transpose() or permute(), the memory becomes "fragmented."If view() fails with a memory error, 
# you must call .contiguous() first:x.transpose(0, 1).contiguous().view(-1)
# """
# print(f"Images shape: {images.shape}")

# print(f"batch size: {images.shape[0]}")
# print(f"channels: {images.shape[1]}")
# print(f"height: {images.shape[2]}")
# print(f"width: {images.shape[3]}")

# # now we need to flatten the image into a 2d metrix: [Bathch, Features]

# flattend_images = images.view(images.shape[0], -1) # -1 means "all the remaining dimensions"    
# print(f"Flattend images shape: {flattend_images.shape}")


# weights = torch.randn(10, 3072)

# print(f"Weights shape: {weights.shape}")


# weights_transposed = weights.T

# print(f"Weights transposed shape: {weights_transposed.shape}")


import torch

# 1. SETUP: 3 Classes and a tiny 3x3 image (9 pixels)
# Classes: 0: "Top Row", 1: "Middle Row", 2: "Bottom Row"
class_names = ["Top Row", "Middle Row", "Bottom Row"]

# 2. THE INPUT: Create one image that has a bright "Top Row"
# 1.0 is bright, 0.0 is dark
# Shape: [1 batch, 9 pixels]
image = torch.tensor([[1.0, 1.0, 1.0, 
                       0.0, 0.0, 0.0, 
                       0.0, 0.0, 0.0]]) 

# 3. THE WEIGHTS: Think of weights as "Templates" or "Filters"
# We create 3 templates (one for each class). 
# Each row in the weight matrix is a template for that class.
weights = torch.tensor([
    [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], # Template 0: Likes Top pixels
    [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], # Template 1: Likes Middle pixels
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]  # Template 2: Likes Bottom pixels
])

# 4. THE MATH: Logits = Image @ Weights.T
# This calculates the "similarity" between our image and each template.
logits = image @ weights.T

print("--- RAW LOGITS ---")
print(logits) 
# Output will be [[3.0, 0.0, 0.0]] 
# Because the image matched 3 pixels in the 'Top' template and 0 in others.

# 5. THE INTERPRETATION: Softmax
# Softmax turns these raw scores into "confidence percentages"
probs = torch.softmax(logits, dim=1)

print("\n--- PROBABILITIES ---")
for i, name in enumerate(class_names):
    print(f"{name}: {probs[0][i]:.2%}")

# 6. THE DECISION: Argmax
prediction = torch.argmax(probs, dim=1)
print(f"\nFINAL DECISION: This image is a '{class_names[prediction.item()]}'")