import os
import numpy as np
import logging
from typing import Optional


def fetch_videos(video_path):
    videos=[]
    with open(video_path, 'r') as file:
        for line in file:
            videos.append(line.strip())
    return videos


def fetch_training_data(training_data_path): #returns just video frames

    data_path_abnormal =training_data_path

    data_path_normal = training_data_path

    batch_size = 30

    abnormals = 170

    normals =160

    abnormal_list = np.random.permutation(abnormals)
    abnormal_list=abnormal_list[:batch_size]

    normal_list = np.random.permutation(normals)
    normal_list = normal_list[:batch_size]
    
    videos = fetch_videos(data_path_abnormal+"/anomaly.txt")
    

    abnormal_features=[]
    for i in abnormal_list:
        vid_path=os.path.join(data_path_abnormal,videos[i] )
        with open(vid_path,'r') as f:
            lines = f.read().splitlines()
        for line in lines:
            abnormal_features.append(np.float32(line.split()))

    abnormal_features=np.array(abnormal_features)    
    
    videos = fetch_videos(data_path_normal+"/normal.txt")
    normal_features=[]

    for i in normal_list:
        vid_path=os.path.join(data_path_normal,videos[i] )
        if (os.path.isfile(vid_path) ):
            with open(vid_path,'r') as f:
                lines = f.read().splitlines()
            for line in lines:
                  normal_features.append(np.float32(line.split()))

    normal_features=np.array(normal_features)
    
    return abnormal_features, normal_features


def fetch_testing_data(test_set_path): # returns videos with dictionary
    data_path_abnormal = test_set_path

    data_path_normal = test_set_path

    batch_size = 30

    abnormals = 170

    normals =160

    abnormal_list = np.random.permutation(abnormals)
    abnormal_list=abnormal_list[:batch_size]

    normal_list = np.random.permutation(normals)
    normal_list = normal_list[:batch_size]

    videos = fetch_videos(data_path_abnormal+"/anomaly.txt")
    
    abnormal_features ={}

    for i in abnormal_list:
        video_path=os.path.join(data_path_abnormal,videos[i] )
        with open(video_path,'r') as f:
            lines = f.read().splitlines()
            key=os.path.basename(videos[i])
            key=os.path.splitext(key)[0]
            #print(key)
            abnormal_features[key]=[]
        for line in lines:
            abnormal_features[key].append(np.float32(line.split()))
        abnormal_features[key]=np.array(abnormal_features[key])
    
    videos = fetch_videos(data_path_normal+"/normal.txt")
    normal_features={}

    for i in normal_list:
        video_path=os.path.join(data_path_normal,videos[i] )
        if (os.path.isfile(video_path) ):
            with open(video_path,'r') as f:
                lines = f.read().splitlines()
                key=os.path.basename(videos[i])
                key=os.path.splitext(key)[0]
                normal_features[key]=[]
            for line in lines:
                  normal_features[key].append(np.float32(line.split()))
            
            normal_features[key]=np.array(normal_features[key])

    return abnormal_features, normal_features


def extract_video_features(video_name, video_path):
    logger = logging.getLogger('anomaly_app')
    features_list_path = os.path.join(video_path, 'features.txt')
    if not os.path.isfile(features_list_path):
        logger.error('Features list not found: %s', os.path.abspath(features_list_path))
        # Fallback: attempt to locate a feature file by name search
        fallback = _find_feature_file_by_name(video_name, [video_path, os.path.join('Feature_extractor', 'out')])
        if fallback:
            logger.info('Using fallback feature file: %s', os.path.abspath(fallback))
            return _load_feature_file(fallback, logger)
        return None

    videos = fetch_videos(features_list_path)
    logger.info('Features catalog loaded from %s with %d entries', features_list_path, len(videos))

    for i,video in enumerate(videos):
        if video_name in video:
            vid_path=os.path.join(video_path,videos[i] )
            if not os.path.isfile(vid_path):
                logger.error('Feature file path listed but missing: %s', os.path.abspath(vid_path))
                return None
            return _load_feature_file(vid_path, logger)

    logger.error('No matching feature file found for video_name="%s" in catalog %s', video_name, features_list_path)
    return None


def _find_feature_file_by_name(video_name: str, search_roots: list) -> Optional[str]:
    """Search for a feature file whose name contains video_name under given roots."""
    candidate_exact = [f"{video_name}.txt", f"{video_name.replace(' ', '_')}.txt"]
    for root in search_roots:
        try:
            if not root or not os.path.isdir(root):
                continue
            for dirpath, _, filenames in os.walk(root):
                # exact matches first
                for fn in filenames:
                    if fn in candidate_exact:
                        return os.path.join(dirpath, fn)
                # then fuzzy contains
                for fn in filenames:
                    if video_name in fn and fn.lower().endswith('.txt'):
                        return os.path.join(dirpath, fn)
        except Exception:
            continue
    return None


def _load_feature_file(path: str, logger: logging.Logger) -> Optional[np.ndarray]:
    try:
        with open(path, 'r') as f:
            lines = f.read().splitlines()
        features=[]
        for line in lines:
            if not line.strip():
                continue
            features.append(np.float32(line.split()))
        arr = np.array(features)
        logger.info('Loaded feature file %s with shape=%s', os.path.basename(path), getattr(arr, 'shape', None))
        return arr
    except Exception as e:
        logger.error('Failed to load feature file %s: %s', path, e)
        return None



def get_test_data_normal():
    path="./data"
    videos = fetch_videos("./data/testing.txt")
    
    features =[]
    for i,video in enumerate(videos):
        vid_path=os.path.join(path,video)
        with open(vid_path,'r') as f:
            lines = f.read().splitlines()
        for line in lines:
            features.append(np.float32(line.split()))
    
    return np.array(features)
        
