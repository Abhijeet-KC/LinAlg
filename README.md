# LoRA Token Classifier Fine-Tuning

This project demonstrates how to fine-tune a Large Language Model (specifically a BERT-based model) for **Token Classification** tasks using **LoRA (Low-Rank Adaptation)**.

## Project Structure

- **`lora-llm-fine-tuning.ipynb`**: The main Jupyter Notebook containing the code to load the dataset, initialize the base model, configure LoRA, train the model, and evaluate the results.
- **`LoRA_requirements.txt`**: List of Python dependencies required to run the project.
- **`token_classifier_lora_model/`**: Directory containing the saved LoRA adapter weights and configuration files after training.
- **`token_class_lora_checkpoints/`**: Directory containing intermediate training checkpoints.

## Context of Use: Linear Algebra in LoRA

This project leverages linear algebra concepts to efficiently fine-tune large pre-trained models.

### The Problem
Fine-tuning a massive pre-trained model (with weights $W_0 \in \mathbb{R}^{d \times k}$) usually involves updating all its parameters. As models grow larger (billions of parameters), this becomes computationally expensive and storage-intensive.

### The Solution: Low-Rank Matrix Decomposition
LoRA hypothesizes that the change in weights ($\Delta W$) during domain-specific adaptation has a low "intrinsic rank". instead of optimizing $\Delta W$ directly (which has $d \times k$ parameters), we represent it as the product of two smaller matrices:

$$
\Delta W = B \times A
$$

Where:
- $B \in \mathbb{R}^{d \times r}$
- $A \in \mathbb{R}^{r \times k}$
- $r$ is the **rank**, which is much smaller than $d$ or $k$ (e.g., $r=8$ or $r=16$).

### Impact
By freezing the original weights $W_0$ and only training matrices $A$ and $B$, we reduce the number of trainable parameters by orders of magnitude. The forward pass becomes:

$$
h = W_0 x + \Delta W x = W_0 x + B(Ax)
$$

This allows high-performance fine-tuning on consumer hardware with significantly less memory usage.

## Getting Started

1. **Install Dependencies**:
   ```bash
   pip install -r LoRA_requirements.txt
   ```

2. **Run the Notebook**:
   Open `lora-llm-fine-tuning.ipynb` and execute the cells to start the training process.

## Usage
The `token_classifier_lora_model` folder contains the adapter weights. You can load these weights on top of the base BERT model using the `peft` library to perform inference on new text.
