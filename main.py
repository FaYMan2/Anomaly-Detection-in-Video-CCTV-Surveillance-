import tkinter as tk
from tkinter import filedialog
from tkinter import ttk
import imageio
from PIL import Image,ImageTk
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import logging
import cv2
from network import *
from loader import *
from utility_functions import *
 

# Logging setup
LOG_DIR = os.path.join('.', 'logs')
os.makedirs(LOG_DIR, exist_ok=True)
logger = logging.getLogger('anomaly_app')
if not logger.handlers:
    logger.setLevel(logging.DEBUG)
    _ch = logging.StreamHandler()
    _ch.setLevel(logging.INFO)
    _fh = logging.FileHandler(os.path.join(LOG_DIR, 'app.log'), mode='a', encoding='utf-8')
    _fh.setLevel(logging.DEBUG)
    _fmt = logging.Formatter('%(asctime)s %(levelname)s: %(message)s')
    _ch.setFormatter(_fmt)
    _fh.setFormatter(_fmt)
    logger.addHandler(_ch)
    logger.addHandler(_fh)

loc,video,delay="",None,0
DETECTION_THRESHOLD = float(os.environ.get('AD_THRESHOLD', '0.3'))
ADAPTIVE_ENABLE = os.environ.get('AD_ADAPTIVE', '1') not in ('0', 'false', 'False')
ADAPTIVE_STD_MULT = float(os.environ.get('AD_STD_MULT', '0.5'))
ADAPTIVE_TOP_K = int(os.environ.get('AD_TOP_K', '3'))
AD_SMOOTH_WIN = max(1, int(os.environ.get('AD_SMOOTH_WIN', '3')))
AD_MIN_SEG_WINDOWS = max(1, int(os.environ.get('AD_MIN_SEG_WINDOWS', '2')))
AD_MAX_SEGMENTS = int(os.environ.get('AD_MAX_SEGMENTS', '7'))
AD_FALLBACK_PERCENTILE = float(os.environ.get('AD_FALLBACK_PERCENTILE', '0.9'))

ph = tf.placeholder('float', [None, None])
output , parameters_1 , parameters_2, parameters_3 = define_network(ph)


init = tf.global_variables_initializer()
sess = tf.Session()
sess.run(init)

saved_model_loader = tf.compat.v1.train.Saver()  # to load the saved model

saved_model_loader.restore(sess, './model/model')
try:
    w1 = sess.run(parameters_1)
    w2 = sess.run(parameters_2)
    w3 = sess.run(parameters_3)
    logger.info('Restored model weights: w1(mean=%.5f,std=%.5f,shape=%s) w2(mean=%.5f,std=%.5f,shape=%s) w3(mean=%.5f,std=%.5f,shape=%s)',
                float(np.mean(w1)), float(np.std(w1)), tuple(w1.shape),
                float(np.mean(w2)), float(np.std(w2)), tuple(w2.shape),
                float(np.mean(w3)), float(np.std(w3)), tuple(w3.shape))
except Exception as e:
    logger.warning('Could not log restored weights stats: %s', e)
f_nos,red_frames=0,[]

def _log_predictions(video_name, scores):
    try:
        out_csv = os.path.join(LOG_DIR, f'predictions_{video_name}.csv')
        with open(out_csv, 'w', encoding='utf-8') as f:
            f.write('index,score,above_threshold\n')
            for i, s in enumerate(scores):
                f.write(f'{i},{float(s):.6f},{int(s>DETECTION_THRESHOLD)}\n')
        logger.info('Saved per-index predictions to %s', out_csv)
    except Exception as e:
        logger.warning('Failed to write predictions CSV: %s', e)

def _compute_motion_scores(video_path, start_frames, num_frames=16):
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error('Fallback motion: cannot open video %s', video_path)
            return np.array([])
        scores = []
        for s in start_frames:
            cap.set(1, int(s))
            prev = None
            score = 0.0
            count = 0
            for _ in range(num_frames):
                ok, frame = cap.read()
                if not ok:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if prev is not None:
                    score += float(np.mean(cv2.absdiff(gray, prev)))
                prev = gray
                count += 1
            if count > 1:
                score /= (count - 1)
            scores.append(score)
        cap.release()
        arr = np.array(scores, dtype=np.float32)
        if arr.size > 0:
            mn, mx = float(np.min(arr)), float(np.max(arr))
            if mx > mn:
                arr = (arr - mn) / (mx - mn)
        return arr
    except Exception as e:
        logger.exception('Fallback motion scoring failed: %s', e)
        return np.array([])


def detect_anomalous_segment(input_video,input_video_name):
    try:
        logger.info('Detect start: input_video=%s video_name=%s', input_video, input_video_name)
        max_processing_sec = 599
        frame_increase=16
        num_frames = 16
        start_frame = 1
        
        frame_count,frame_rate=count_frames(input_video)
        
        end_frame = min(frame_count, int(max_processing_sec * frame_rate)) -num_frames
        
        start_frames=list(range(start_frame, end_frame, frame_increase))
        logger.info('Video stats: frame_count=%d fps=%.2f start_frames=%d', frame_count, frame_rate, len(start_frames))
        
        features = extract_video_features(input_video_name,"./data")
        fallback_mode = False
        if features is None or (hasattr(features, 'size') and features.size == 0):
            logger.warning('No ML features found; using fallback motion-based scoring for %s', input_video_name)
            model_output = _compute_motion_scores(input_video, start_frames, num_frames)
            if model_output.size == 0:
                return [], np.array([]), np.array([])
            fallback_mode = True
        else:
            logger.info('Features loaded for %s: shape=%s', input_video_name, getattr(features, 'shape', None))
            model_output=sess.run(output,feed_dict={ph: features})
            model_output=model_output.flatten()

        # Align the frame bins with the number of model outputs
        frame_bin=np.round(np.linspace(1, len(start_frames), num=len(model_output)+1))

        # Optional smoothing to reduce noise
        if AD_SMOOTH_WIN > 1 and len(model_output) >= AD_SMOOTH_WIN:
            kernel = np.ones(AD_SMOOTH_WIN, dtype=np.float32) / float(AD_SMOOTH_WIN)
            model_output = np.convolve(model_output, kernel, mode='same')
        
        # Logging model output statistics
        try:
            logger.info('Model output stats for %s: len=%d min=%.4f max=%.4f mean=%.4f thr=%.3f',
                        input_video_name, len(model_output), float(np.min(model_output)), float(np.max(model_output)), float(np.mean(model_output)), DETECTION_THRESHOLD)
            logger.debug('Scores: %s', np.array2string(model_output, precision=4, separator=','))
            _log_predictions(input_video_name, model_output)
        except Exception as e:
            logger.warning('Logging of model outputs failed: %s', e)

        # Thresholding
        if fallback_mode:
            thr_val = float(np.quantile(model_output, AD_FALLBACK_PERCENTILE)) if len(model_output)>0 else 1.0
            predicted=np.where(model_output>=thr_val)[0]
            logger.info('Fallback thresholding: percentile=%.2f thr=%.4f', AD_FALLBACK_PERCENTILE, thr_val)
        else:
            predicted=np.where(model_output>DETECTION_THRESHOLD)[0]
        used_adaptive=False
        if ADAPTIVE_ENABLE and len(predicted)==0 and len(model_output)>0:
            mu = float(np.mean(model_output))
            sd = float(np.std(model_output))
            adaptive_thr = mu + ADAPTIVE_STD_MULT * sd
            cand = np.where(model_output>adaptive_thr)[0]
            if len(cand)==0:
                cand = np.argsort(model_output)[-min(ADAPTIVE_TOP_K, len(model_output)) :]
            predicted = np.sort(cand)
            used_adaptive=True

        # Group contiguous indices into segments (handles singletons)
        groups=[]  # list of (start_idx, end_idx)
        if len(predicted)>0:
            group_start_idx = predicted[0]
            group_end_idx = predicted[0]
            for idx in predicted[1:]:
                if idx == group_end_idx + 1:
                    group_end_idx = idx
                else:
                    groups.append((group_start_idx, group_end_idx))
                    group_start_idx = idx
                    group_end_idx = idx
            groups.append((group_start_idx, group_end_idx))

        # Filter by minimum windows per segment
        groups = [g for g in groups if (g[1] - g[0] + 1) >= AD_MIN_SEG_WINDOWS]

        # Rank and limit by mean score per segment
        if AD_MAX_SEGMENTS > 0 and len(groups) > AD_MAX_SEGMENTS:
            group_scores = [float(np.mean(model_output[g[0]:g[1]+1])) for g in groups]
            top_idx = np.argsort(group_scores)[-AD_MAX_SEGMENTS:]
            groups = [groups[i] for i in sorted(top_idx)]

        # Map to frame ranges
        video_segments=[]
        for g in groups:
            seg_start = int(frame_bin[g[0]] * 16)
            seg_end = int(frame_bin[g[1]] * 16 + 16)
            video_segments.append([seg_start, seg_end])

        video_map=frame_bin[predicted]*16 if len(predicted)>0 else np.array([])
        if used_adaptive:
            logger.info('Adaptive selection used: STD_MULT=%.3f TOP_K=%d', ADAPTIVE_STD_MULT, ADAPTIVE_TOP_K)
        logger.info('Predicted indices: %s', predicted.tolist() if hasattr(predicted, 'tolist') else predicted)
        if len(video_segments)>0:
            seg_str = '; '.join([f'{s}-{e} (frames), ~{round((s*(delay/1000.0)),2)}s-{round((e*(delay/1000.0)),2)}s' for s,e in video_segments])
        else:
            seg_str = 'None'
        logger.info('Generated %d anomalous segment(s) for %s: %s', len(video_segments), input_video_name, seg_str)
        return video_segments,video_map,model_output 
    except Exception as e:
        logger.exception('Detection failed for %s: %s', input_video_name, e)
        return [], np.array([]), np.array([])
    

def get_anomalous_segment_from_video(input_video,input_video_name,output_dir):
    video_segments, video_map, model_output=detect_anomalous_segment(input_video,input_video_name)
    
    #path to store Video segment
    path = os.path.join(output_dir,input_video_name)
    os.makedirs(path, exist_ok=True)
    
    for start, end in video_segments:
        num_frames = int(end-start)
        get_video_frames(input_video,start,path,num_frames)
     
    output_video=os.path.join(path,input_video_name)
    if len(video_segments)>0:
        generate_video_from_image(path,output_video+".avi")
    
    return video_map, model_output


fct_id=-1
def stream():
    global fct_id,f_nos
    try:
        image=video.get_next_data()
        frame_image=Image.fromarray(image)
        frame_image=ImageTk.PhotoImage(frame_image)
        label_file_selected.config(image=frame_image)
        label_file_selected.image=frame_image
        f_nos+=1
        if red_frames and f_nos in red_frames:
            label_disp.configure(bg="red")
            fct_id+=1
        elif red_frames:
            if fct_id<len(red_frames) and f_nos>red_frames[fct_id]+25:
                label_disp.configure(bg="green")
        label_file_selected.after(delay,lambda: stream())
    except:
        video.close()
        label_file_selected.config(text="Please choose a different file")
        return
        

def browseFiles(): 
    global loc,video,delay,f_nos,red_frames
    label_file_selected.config(text="Processing...")
    f_nos=0
    filename = filedialog.askopenfilename(initialdir = "/", 
                                          title = "Select a File", 
                                          filetypes = (("Video files", 
                                                        "*.mp4*"), 
                                                       ("all files", 
                                                        "*.*")))        
    loc= filename
    
    video=imageio.get_reader(loc)
    delay= int(1000/video.get_meta_data()['fps'])
    anomalous_frames,model_output=[],0
   
    try:
        video_name = ""
        name_start1 = loc.rfind("/")
        name_start2 = loc.rfind("\\")
        if (name_start1==-1 and name_start2==-1):
            video_name = loc.replace('.mp4', '')
        elif (name_start1==-1 and name_start2>-1):
            video_name = loc[name_start2+1:].replace('.mp4', '')
        elif (name_start1>-1 and name_start2==-1):
            video_name = loc[name_start1+1:].replace('.mp4', '')
        logger.info('Selected video: %s (fps=%s)', video_name, str(1000.0/delay if delay else 'unknown'))
        anomalous_frames, model_output=get_anomalous_segment_from_video(loc,video_name,"./frames")
    except Exception as e:
        logger.exception('End-to-end detection failed for %s: %s', loc, e)
        anomalous_frames = []
        model_output = 0
   
    if len(anomalous_frames)>0:
        label_file_explorer.config(text="Anomalies found!",fg="red",font=("Helvetica",12))
        red_frames=anomalous_frames.copy()
        red_frames= list(map(int,red_frames))
        logger.info('Anomalies found at frames: %s', red_frames)
    else:
        logger.info('No anomalies detected for %s. Consider lowering AD_THRESHOLD (current=%.3f).', video_name, DETECTION_THRESHOLD)
    stream()
    

def close():
    global f_nos
    f_nos=0
    if video is not None:
        video.close()
        
   
       
if __name__ == '__main__':   
                                                                                               
    window = tk.Tk() 
    window.title('Surveillance') 
    window.geometry("600x400") 
    window.config(background = "black") 
       
    label_file_explorer = tk.Label(window,height=2
                                ,text = "Find Suspicious Activities!", 
                                 font=("Helvetica",18),fg="blue",bg="Black") 
       
    label_file_selected = tk.Label(window, text="Select a Video",bg="Black"
                                   ,fg="red",font=("Helvetica",12))
    
    button_explore = ttk.Button(window,  
                            text = "Browse Files", 
                            command = browseFiles)
    
    label_disp = tk.Label(window, text="", bg="green",relief="sunken",width=10)
    button_close_video= ttk.Button(window, text="Stop",
                                   command=lambda: close())   
    
    label_file_explorer.pack(fill=tk.X) 
    label_file_selected.pack(fill=tk.X,pady=20)
    button_explore.place(x=170,y=350) 
    label_disp.place(x=270,y=350)
    button_close_video.place(x=370,y=350) 
       
    window.mainloop() 
