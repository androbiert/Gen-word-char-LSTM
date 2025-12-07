# LSTM Text Generation Project

## Project Idea 💡
This project demonstrates how to build, train, and deploy a **Long Short-Term Memory (LSTM)** neural network for text generation. The model learns to generate text character-by-character or word-by-word based on the style of the training data .

The core idea is to train a Recurrent Neural Network (specifically an LSTM) to predict the next token (character or word) in a sequence, given the previous tokens. Once trained, we can "seed" the model with a prompt and have it hallucinate new text that mimics the training corpus.

## Project Structure 📂

Here is a breakdown of every file in the project:

### Root Directory
*   **`app.py`**: The web application built with [Streamlit](https://streamlit.io/). It provides a user-friendly interface to interact with the trained models, adjust generation parameters (like temperature), and visualize the output in real-time.
*   **`train.py`**: The training script. Run this file to train a new model on your own text data. It handles:
    *   Loading text data from a file.
    *   Tokenization (Character or Word level).
    *   Building the vocabulary.
    *   Training the LSTM model.
    *   Saving the model (`model.pth`) and vocabulary (`vocab.json`) to the `checkpoints/` folder.
*   **`requirements.txt`**: Lists the Python dependencies required to run the project (e.g., `torch`, `streamlit`, `tqdm`).

### Source Code (`src/`)
This folder contains the core logic and modules:
*   **`config.py`**: Defines the `LMConfig` class. This is a configuration object that stores model hyperparameters like:
    *   `vocab_size`: Number of unique characters/words.
    *   `emb_dim`: Size of the embedding vector.
    *   `hidden_dim`: Number of features in the LSTM hidden state.
    *   `num_layers`: Number of stacked LSTM layers.
*   **`data.py`**: Handles data processing.
    *   `CharDataset`: A PyTorch Dataset class that chunks the text into input sequences ($x$) and target sequences ($y$).
    *   `create_dataloaders`: Helper function to create training and validation DataLoaders.
*   **`model.py`**: Defines the Neural Network architecture (`CharLSTM`).
    *   It consists of an **Embedding Layer** (to convert tokens to vectors), an **LSTM Layer** (to process the sequence history), and a **Linear Layer** (to map hidden states to vocabulary logits).
*   **`trainer.py`**: Contains the training loop logic.
    *   `iterate_epoch`: Runs a single pass over the data (training or validation).
    *   `train_model`: Orchestrates the entire training process over multiple epochs and saves the best model.
*   **`utils.py`**: Collection of utility functions:
    *   `load_vocab`/`build_vocab`: Manages the mapping between characters/words and integer IDs.
    *   `encode`/`decode`: Converts text to integers and vice-versa.
    *   `sample_next_token`: The logic for generating the next token, including Temperature scaling and Top-K sampling.

## App Demo Explanation (`app.py`) 

When you run `streamlit run app.py`, you launch an interactive dashboard. Here's how it works:

1.  **Sidebar Configuration**:
    *   **Select Model**: You can switch between a **Character Level** model (generates one char at a time) and a **Word Level** model (generates whole words).
    *   **Temperature**: Controls the "creativity" of the model.
        *   Low (e.g., 0.2): Predictable, safe, repetitive.
        *   High (e.g., 1.0+): Random, creative, potentially nonsensical.
    *   **Max Tokens**: Determines how long the generated text should be.
    *   **Top-K Sampling**: A technique to truncate the probability distribution to the top $K$ most likely tokens, preventing the model from choosing very rare/bad tokens.

2.  **Input Section**:
    *   You are provided with a text area to enter a **Prompt**. This is the "seed" text that the LSTM uses to initialize its hidden state.
    *   Example: *"my name is ..."*

3.  **Generation Process**:
    *   When you click **✨ Generate Text**, the app translates your prompt into numbers (IDs) using the loaded vocabulary.
    *   It feeds these IDs into the model to build up context.
    *   It then enters a loop to generate new tokens one by one.
    *   The Output is updated in real-time (streaming), so you can watch the AI write!

4.  **Output & Metrics**:
    *   The generated text is highlighted to distinguish it from your prompt.
    *   Metrics like **Time Taken**, **Tokens Generated**, and **Generation Speed** (tokens/sec) are displayed below.
    *   You can download the result as a `.txt` file.

## How to Run

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Train a Model** (Optional, if you want new weights):
    ```bash
    # Train character level
    python train.py --epochs 10 --level char

    # Train word level
    python train.py --epochs 10 --level word
    ```

3.  **Run the App**:
    ```bash
    streamlit run app.py
    ```
