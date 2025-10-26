import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from dataset import sequence

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#device = 'cpu'
#print(device)

(x_train, t_train), (x_test, t_test) = sequence.load_data('addition.txt')
char_to_id, id_to_char = sequence.get_vocab()

x = torch.tensor(x_train, dtype=torch.long).to(device)
t = torch.tensor(t_train, dtype=torch.long).to(device)

x_test = torch.tensor(x_test, dtype=torch.long).to(device)
t_test = torch.tensor(t_test, dtype=torch.long).to(device)

class Seq2Seq(nn.Module):
    def __init__(self, xs, ts, questionSize, answerSize, vocabSize, wordvecSize, hiddenSize):
        super(Seq2Seq, self).__init__()
        self.encoder = Encoder(vocabSize, wordvecSize, hiddenSize)
        self.decoder = Decoder(vocabSize, wordvecSize, hiddenSize)


    def forward(self, xs, ts):
        h = self.encoder(xs)
        score = self.decoder(h, ts)
        #output = torch.argmax(score, axis=2)
        #self.loss_layer(score, ts)
        return score


class Encoder(nn.Module):
    def __init__(self, vocabSize, wordvecSize, hiddenSize):
        super(Encoder, self).__init__()
        self.embedding = nn.Embedding(vocabSize, wordvecSize)
        self.lstm = nn.LSTM(wordvecSize, hiddenSize, 1, batch_first=True)

    def forward(self, xs):
        wordvecs = self.embedding(xs)
        ys, (h, c) = self.lstm(wordvecs)
        #h = hs[:, -1, :]
        return h


class Decoder(nn.Module):
    def __init__(self, vocabSize, wordvecSize, hiddenSize):
        super(Decoder, self).__init__()
        self.embedding = nn.Embedding(vocabSize, wordvecSize)
        self.lstm = nn.LSTM(wordvecSize, hiddenSize, 1, batch_first=True)
        self.affine = nn.Linear(hiddenSize, vocabSize)
    
    def forward(self, h, xs):
        wordvecs = self.embedding.forward(xs)
        ys = torch.full(xs.shape, 5)
        ys[:, 0:-1] = xs[:, 1:]
        ys, (h, c) = self.lstm(wordvecs)
        score = self.affine(ys)
        return score
    

model = Seq2Seq(x_train, t_train, x_train.shape[1], t_train.shape[1], len(char_to_id), 16, 128).to(device)

# ----- 3. 학습 설정 -----
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# ----- 4. 학습 루프 -----
epochs = 10
for epoch in range(epochs):
    optimizer.zero_grad()
    output = model(x, t)
    print(type(criterion))
    loss = criterion(output.transpose(1,2), t)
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