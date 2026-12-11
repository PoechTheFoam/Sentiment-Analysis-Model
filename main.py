import os
import torch
import numpy as np
import evaluate
from datasets import load_dataset
from transformers import AutoTokenizer
from transformers import DataCollatorWithPadding
from transformers import AutoModelForSequenceClassification
from huggingface_hub import notebook_login
from transformers import TrainingArguments, Trainer
push_to_hub=True

def main():
    print("Hello from python-relearn!")
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    imdb=load_dataset("stanfordnlp/imdb")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    torch.cuda.is_available()
    small_train_dataset = imdb["train"].shuffle(seed=42).select([i for i in list(range(3000))])
    small_test_dataset = imdb["test"].shuffle(seed=42).select([i for i in list(range(300))])
    def preprocess_function(examples):
        return tokenizer(examples["text"], truncation=True) 
    tokenized_train = small_train_dataset.map(preprocess_function, batched=True)
    tokenized_test = small_test_dataset.map(preprocess_function, batched=True)
    def compute_metrics(eval_pred):
        load_accuracy = evaluate.load("accuracy")
        load_f1 = evaluate.load("f1")

        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        accuracy = load_accuracy.compute(predictions=predictions, references=labels)["accuracy"]
        f1 = load_f1.compute(predictions=predictions, references=labels)["f1"]
        return {"accuracy": accuracy, "f1": f1}
    repo_name = "/content/drive/MyDrive/AI_ML Projects/finetuning-sentiment-model-3000-samples"
 
    training_args = TrainingArguments(
    output_dir=repo_name,
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    dataloader_pin_memory=False,
    num_train_epochs=2,
    weight_decay=0.01,
    save_strategy="epoch",
    push_to_hub=True,
    )
    
    trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    )

    has_checkpoint = os.path.isdir(repo_name) and any(
        name.startswith("checkpoint-") for name in os.listdir(repo_name)
    )
    
    trainer.train(resume_from_checkpoint=has_checkpoint)

    final_model_dir = "/content/drive/MyDrive/AI_ML Projects/final-sentiment-model"
    trainer.save_model(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)
    print(f"Training complete! Final model saved to {final_model_dir}")


if __name__ == "__main__":
    main()
