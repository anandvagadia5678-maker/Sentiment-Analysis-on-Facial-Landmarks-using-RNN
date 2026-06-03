import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import argparse
from lib.config import config, update_config
import inference as inf
from face_detector.detector import Detector
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn


#arguments
def parse_args():

    parser = argparse.ArgumentParser(description='Train Face Alignment')

    parser.add_argument('--cfg', help='experiment configuration filename',
                        required=True, type=str)
    parser.add_argument('--model-file', help='model parameters', required=True, type=str)

    args = parser.parse_args()
    update_config(config, args)
    return args

# convert string to integer
def atoi(s):
    n = 0
    for i in s:
        n = n*10 + ord(i) - ord("0")
    return n

def main():
    #read and load the dataframe.
    df =pd.read_csv('"D:/project-2/HRNETDEF/HRNet-Facial-Landmark-Detection-master/data/fer/fer2013.csv"')
    mat = np.zeros((48,48),dtype=np.uint8)
    args = parse_args()

    #empty list of rows
    rows=[]

    #load pre-trained HR-Net model, fine-tuned to COFW dataset.
    model = inf.load_pretrained_model(args, config)
    
    #set a threshold value for the face detector.
    threshold = 0.7

    # Construct a face detector.
    detector_face = Detector('assets/face_model')


    # read images and create annotations
    for i in tqdm(range(len(df))):
        txt = df['pixels'][i]
        words = txt.split()

        # the image size is 48x48
        for j in range(2304):
            xind = j // 48
            yind = j % 48
            mat[xind][yind] = atoi(words[j])

        img = Image.fromarray(mat)

        # get the faces in the image and their landmarks
        faces, preds = inf.detect_face_landmarks(detector_face, model, img ,threshold)
        for p in preds:
            row= { 
                'landmarks' : p,
                'emotion' : df['emotion'][i]
            }
            rows.append(row)
    new_df=pd.DataFrame(rows)
    print("new dataframe created with shape {}" .format(new_df.shape))





if __name__ == '__main__':
    main()
