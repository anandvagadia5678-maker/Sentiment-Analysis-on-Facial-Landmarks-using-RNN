import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from model import Lama
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import ast

def main():
    #load model
    model = Lama(29)

    # Load CSV
    df = pd.read_csv("d:/project-2/HRNETDEF/HRNet-Facial-Landmark-Detection-master/landmarkmood.csv")

    #removing uneccessary moods:
    df = df[df['emotion'] != 'Ahegao']
    df = df[df['emotion'] != 'Surprise']

    #separate the data into dependent and independant variables
    x = df['landmarks']
    y = df['emotion']

    #encode the labels:
    encoder = LabelEncoder()
    y= encoder.fit_transform(y)

    #convert the strings in the dataset to tensors with float
    def str_to_tens(str):
        tensor_string = str.replace("tensor(", "").replace(")", "")
        tensor_data = ast.literal_eval(tensor_string)
        tensor = torch.tensor(tensor_data, dtype=torch.float32).clone().detach().contiguous()
        return tensor
    
    x = x.apply(str_to_tens)

    # split the dataset into train, test and val:
    # keep shuffle off as we are testing and validating in other files
    x_train, x_test, y_train, y_test = train_test_split( x, y, test_size=0.2, shuffle=True)

    #convert a series to a tensor
    def ser_2_ten(x_train):
        listtrain = []
        for i in x_train.to_numpy():
            listtrain.append(i)

        x_train= torch.stack(listtrain)
        return x_train
    
    x_train = ser_2_ten(x_train)
    x_test = ser_2_ten(x_test)

    #if someone wants to convert the datapoints to euclidean distances:
    def euclidean(x):
        x_new=[]
        for lm in tqdm(x):
            x_row=[]
            for i in range(len(lm)):
                for j in range(len(lm)):
                    x_row.append(np.linalg.norm(np.array(lm[i]) - np.array(lm[j])))
            x_new.append(torch.tensor(x_row))
        return torch.stack(x_new)

    #x_train = euclidean(x_train)
    #x_test = euclidean(x_test)

    current_shape = x_train[0].shape
    print(current_shape)
    for i in x_train:
        if i.shape != current_shape: 
            print(i.shape)
            current_shape = i.shape

    # a simple dataloader:
    def get_a_load(x,y, b_size=32, shuffle=False):
        print(x.shape)
        dataset = TensorDataset(x.transpose(1,2),torch.tensor(y, dtype=torch.long))
        return DataLoader(dataset , batch_size=b_size, shuffle=shuffle, num_workers=int(b_size/4), pin_memory=True)

    #set batch size and epochs
    b_size =32
    epochs =50

    # use the dataloader:
    trainloader = get_a_load(x_train,y_train, shuffle = True)
    valloader = get_a_load(x_test,y_test)

    #get criterion
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr= 0.000001)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=1)

    #function to save a checkpoint with the best accuracy
    def save_checkpoint(model, optimizer, epoch, accuracy, best_accuracy, checkpoint_path='Lama_fer.pth'):
        if accuracy > best_accuracy:
            print(f"Saving checkpoint at epoch {epoch} with accuracy {accuracy:.4f}")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'accuracy': accuracy,
            }, checkpoint_path)
            return accuracy  # Return the new best accuracy
        return best_accuracy  # If no improvement, return the same accuracy
    
    

    best_acc=0
    curr_acc=0
    metrics_df = []

    #training loop, nothing special.
    for epoch in range(1,epochs+1):
        model.train()
        r_loss = 0
        total = 0
        correct = 0
        tl= tqdm(trainloader, desc=f"Epoch {epoch}/{epochs}")
        for lmks, emo in tl:
            optimizer.zero_grad()
            outputs = model(lmks)
            loss = criterion(outputs, emo)
            loss.backward()
            optimizer.step()

            r_loss += loss.item()
            total += emo.size(0)
            correct += (outputs.argmax(dim=1) == emo).sum().item()

            curr_acc = correct / total
            avg_loss = r_loss / total
            tl.set_postfix (loss= avg_loss, acc = curr_acc)
        #validate the model to get metrics during training
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0

        with torch.no_grad():
            for lmks, emo in valloader:
                outputs = model(lmks)
                loss = criterion(outputs, emo)
                val_loss += loss.item()
                val_total += emo.size(0)
                val_correct += (outputs.argmax(dim=1) == emo).sum().item()

        val_acc = val_correct / val_total
        val_avg_loss = val_loss / val_total
        scheduler.step(val_avg_loss)
        #save checkpoint
        metrics_df.append({
                'loss': avg_loss,
                'acc' : val_acc,
                'epoch' : epoch
            })

        print(f"val_loss : {val_avg_loss}   val_accuracy: {val_acc}")   
        best_acc = save_checkpoint(model,optimizer, epoch, accuracy=val_acc, best_accuracy=best_acc)
        print("Current LR:", scheduler.get_last_lr())
        print("model saved with accuracy: {}".format(best_acc))
    metrics_df = pd.DataFrame(metrics_df)
    metrics_df.to_csv("trainlogs.csv")


if __name__ == '__main__':
    main()


