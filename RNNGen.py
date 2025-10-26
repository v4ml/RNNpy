import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from dataset import sequence
from dataset import ptb

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#device = 'cpu'
#print(device)

corpus, word_to_id, id_to_word = ptb.load_data('train')
corpus_val, _, _ = ptb.load_data('val')
corpus_test, _, _ = ptb.load_data('test')
corpus_test, word_to_id_test, id_to_word_test = ptb.load_data('test')

t_corpus = np.empty(len(corpus), dtype='int')
t_corpus = corpus[1:]
x_corpus = corpus[:-1]
x_corpus = torch.tensor(x_corpus, dtype=torch.long).contiguous().to(device)
t_corpus = torch.tensor(t_corpus, dtype=torch.long).contiguous().to(device)

x_corpus = x_corpus.unsqueeze(0)  # (1, seq_len)
t_corpus = t_corpus.unsqueeze(0)

class RNNGen(nn.Module):
    def __init__(self, x_corpus, t_corpus, vocabSize, wordvecSize, hiddenSize):
        super(RNNGen, self).__init__()
        self.embedding = nn.Embedding(vocabSize, wordvecSize)
        self.lstm = nn.LSTM(wordvecSize, hiddenSize, 2, batch_first=True)
        self.linear = nn.Linear(hiddenSize, vocabSize)


    def forward(self, xs, ts):
        wordvecs = self.embedding.forward(xs)
        wordvecs = wordvecs.contiguous()
        print("xs shape:", xs.shape)
        print("wordvecs shape:", wordvecs.shape)
        print("is_contiguous:", wordvecs.is_contiguous())
        ys, (h, c) = self.lstm.forward(wordvecs)
        score = self.linear(ys)

        return score

batch_size = 20
wordvecSize = 650
hiddenSize = 650
vocabSize = len(id_to_word)
time_size = 35
lr = 20.0
max_epoch = 40
max_grad = 0.25
dropout = 0.5
eval_interval = 20


model = RNNGen(x_corpus, t_corpus, vocabSize, wordvecSize, hiddenSize).to(device)

# ----- 3. 학습 설정 -----
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# ----- 4. 학습 루프 -----
epochs = 200
for epoch in range(epochs):
    optimizer.zero_grad()
    output = model(x_corpus, t_corpus)
    print(type(criterion))
    loss = criterion(output.transpose(1,2), t_corpus)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 20 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}")


# ----- 5. 평가 -----
model.eval()
with torch.no_grad(): 
    output_test = model(x_test, t_test)
    pred = torch.argmax(output_test, dim=2)

correct = (pred == t_test).float().mean()
print(f"Test Accuracy : {correct.item()*100:.2f}")

for i in range(100):#x_test.shape[0]):
    input_seq = ''.join([id_to_char[id.item()] for id in x_test[i]])
    target_seq = ''.join([id_to_char[id.item()] for id in t_test[i]])
    pred_seq = ''.join([id_to_char[id.item()] for id in pred[i]])

    print(f'input : {input_seq}', f'/ target : {target_seq}', f' = predict : {pred_seq}')
    #print('-'*30)