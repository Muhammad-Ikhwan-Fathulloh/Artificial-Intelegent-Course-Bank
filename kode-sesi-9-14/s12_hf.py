from transformers import pipeline, AutoTokenizer

# 1) Sentimen teks Indonesia (model dari Hugging Face Hub)
clf = pipeline("sentiment-analysis",
               model="w11wo/indonesian-roberta-base-sentiment-classifier")
print(clf("Pelayanannya cepat dan ramah sekali!"))

# 2) Named Entity Recognition
ner = pipeline("ner", model="cahya/bert-base-indonesian-NER",
               aggregation_strategy="simple")
print(ner("Joko Widodo meresmikan MRT di Jakarta."))

# 3) Lihat tokenizer sub-kata sebuah model
tok = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")
print(tok.tokenize("Pemakanan sehat itu penting"))
