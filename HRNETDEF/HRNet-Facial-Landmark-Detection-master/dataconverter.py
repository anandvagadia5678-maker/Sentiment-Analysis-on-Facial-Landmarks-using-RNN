import os
import pprint
import argparse
import cv2
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
import sys
import h5py
import numpy as np
from face_detector.detector import Detector
from hdf5storage import loadmat
from lib.core.evaluation import decode_preds, get_preds
from postprocessing import parse_heatmaps, draw_marks
from preprocessing import normalize
import lib.models as models
from lib.config import config, update_config
from lib.utils import utils

import numpy as np
import pandas as pd
import PIL
from tqdm import tqdm

def parse_args():

    parser = argparse.ArgumentParser(description='Train Face Alignment')

    parser.add_argument('--cfg', help='experiment configuration filename',
                        required=True, type=str)
    parser.add_argument('--model-file', help='model parameters', required=True, type=str)

    args = parser.parse_args()
    update_config(config, args)
    return args

def load_pretrained_model(args, config):

    logger, final_output_dir, tb_log_dir = \
        utils.create_logger(config, args.cfg, 'test')

    logger.info(pprint.pformat(args))
    logger.info(pprint.pformat(config))

    cudnn.benchmark = config.CUDNN.BENCHMARK
    cudnn.determinstic = config.CUDNN.DETERMINISTIC
    cudnn.enabled = config.CUDNN.ENABLED

    config.defrost()
    config.MODEL.INIT_WEIGHTS = False
    config.freeze()
    model = models.get_face_alignment_net(config)

    gpus = list(config.GPUS)
    model = nn.DataParallel(model, device_ids=gpus).cuda()

    # load model
    state_dict = torch.load(args.model_file)
    if 'state_dict' in state_dict.keys():
        state_dict = state_dict['state_dict']
        model.load_state_dict(state_dict)
    else:
        model.module.load_state_dict(state_dict)
    return model

def detect_face_landmarks(facedetector, model, img, threshold):
    detector_face = facedetector

    _image = detector_face.preprocess(img)


    # Run the model
    boxes, scores, _ = detector_face.predict(_image, threshold)

    # Transform the boxes into squares.
    boxes = detector_face.transform_to_square(
        boxes, scale=1.22, offset=(0, 0.13))

    # Clip the boxes if they cross the image boundaries.
    boxes, _ = detector_face.clip_boxes(
        boxes, (0, 0, img.shape[0], img.shape[1]))
    boxes = boxes.astype(np.int32)
    center = []
    scale = []
    faces_orig = []
    i=0
    if boxes.size > 0:
        faces = []
        for facebox in boxes:
            # Crop the face image
            top, left, bottom, right = facebox
            face_image = img[top:bottom, left:right]
            # Preprocess it.
            face_image = cv2.resize(face_image, (256, 256))
            faces_orig.append(face_image)
            face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            face_image = normalize(np.array(face_image, dtype=np.float32))
            face_image = face_image.transpose(2,0,1)
            faces.append(face_image)
            center.append([256/2,256/2])
            scale.append((256/200))

        faces = np.array(faces, dtype=np.float32)

        # Do prediction.
        score_map= model(torch.tensor(faces))
        #get the predicted pts
        score_map = score_map.data.cpu()
        preds = decode_preds(score_map, center, scale, [64,64])
        return faces_orig, preds
    #if face isn't found in the image.
    else:
        return 1,1
    

# convert string to integer
def atoi(s):
    n = 0
    for i in s:
        n = n*10 + ord(i) - ord("0")
    return n

def create_df():
    #read and load the dataframe.
    df =pd.read_csv("D:/project-2/HRNETDEF/HRNet-Facial-Landmark-Detection-master/data/fer/data.csv")
    path = "D:/project-2/HRNETDEF/HRNet-Facial-Landmark-Detection-master/data/fer/dataset/"

    args = parse_args()

    #empty list of rows
    rows=[]

    #load pre-trained HR-Net model, fine-tuned to COFW dataset.
    model = load_pretrained_model(args, config)
    
    #set a threshold value for the face detector.
    threshold = 0.7

    # Construct a face detector.
    detector_face = Detector('assets/face_model')

    print(path+ df['path'][0])


    # read images and create annotations
    for i in tqdm(range(len(df))):
        imgpth = path + df['path'][i]
        img = cv2.imread(imgpth)

        # get the faces in the image and their landmarks
        faces, preds = detect_face_landmarks(detector_face, model, img ,threshold)
        if isinstance(faces, list) and isinstance(preds, torch.Tensor):
            for p in preds:
                row= { 
                    'landmarks' : p.item(),
                    'emotion' : df['label'][i]
                }
                rows.append(row)
    new_df=pd.DataFrame(rows)
    print("new dataframe created with shape {}" .format(new_df.shape))
    return new_df


def main():
    """
    # Load .mat file
    mat_file = loadmat("D:/project-2/HRNETDEF/HRNet-Facial-Landmark-Detection-master/data/cofw/COFW_test_color.mat")

    # Extract images
    images = mat_file['IsT']

    # Select the first image
    img = images[0][0]
    # Print shape and type
    print(img.shape)
    print(type(img))

    # Display the image
    cv2.imwrite("D:/project-2/HRNETDEF/HRNet-Facial-Landmark-Detection-master/input1.jpg", img)

    # Test Image
    imgpth="D:/project-2/HRNETDEF/HRNet-Facial-Landmark-Detection-master/images/WIN_20220810_22_56_59_Pro.jpg"
    img = cv2.imread(imgpth)
    #load the model

    args = parse_args()

    model = load_pretrained_model(args, config)
    #now that the model is loaded, get the heatmap
    threshold = 0.7

    # Construct a face detector.
    detector_face = Detector('assets/face_model')

    faces, preds = detect_face_landmarks(detector_face, model, img ,threshold)

    if faces is not None:
        i=0
        for face,pred in zip(faces,preds):
            imgname="faceimage" + str(i) + ".jpg"
            cv2.imwrite(imgname, face)
            ii = cv2.imread(imgname)
            for p in pred:
                x = int(p[0])
                y = int(p[1])
                cv2.circle(ii,(int(x),int(y)),radius=2,color=(0,0,255),thickness=-1)
            i=i+1
            cv2.imwrite("faceimage.jpg",ii)
    """
    new_df = create_df()
    new_df.to_csv('landmarkmood.csv')
    print("dataframe saved")




    


if __name__ == '__main__':
    main()


