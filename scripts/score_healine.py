from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

model = AutoModelForSequenceClassification.from_pretrained('ProsusAI/finbert')
tokenizer = AutoTokenizer.from_pretrained('ProsusAI/finbert')

headline = 'Apple addresses early iPhone Duo display failures'
inputs = tokenizer(headline, return_tensors='pt', truncation=True, max_length=512)
outputs = model(**inputs)
probs = torch.softmax(outputs.logits, dim=1)[0]

labels = ['Negative', 'Neutral', 'Positive']
for label, prob in zip(labels, probs):
    print(f'  {label}: {prob.item():.4f} ({prob.item()*100:.1f}%)')
print(f'  Sentiment score: {probs[2].item() - probs[0].item():+.4f}  (P(pos) - P(neg))')
print(f'  Label: {labels[probs.argmax().item()]}')