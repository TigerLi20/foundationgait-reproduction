The detailed subset information of Gait3D is as follows:
Subset	  IDs	Sequences      Frames
Train set	  3,000	18,940	      2,459,545
Probe set	  1,000	1,000	      123,425
Gallery set	  1,000	5,369	      696,269
Total	  4,000	25,309	      3,279,239

You can decompress the compressed package with the following command:
zip 3D_SMPLs_part.zip 3D_SMPLs_part.z* -s=0 --out 3D_SMPLs.zip
unzip 3D_SMPLs.zip
unzip 2D_Poses.zip
unzip 2D_Silhouettes.zip
unzip Gait3D-pkls.zip

Folder structure after decompression should be as follows:
├── 2D_Poses
    ├── 0000
        ├── camid0_videoid2
            ├── seq0
                ├── human_crop_f11627.txt
                ├── human_crop_f11628.txt
                ├── human_crop_f11629.txt
├── 2D_Silhouettes
    ├── 0000
        ├── camid0_videoid2
            ├── seq0
                ├── human_crop_f11627.png
                ├── human_crop_f11628.png
                ├── human_crop_f11629.png
├── 3D_SMPLs
    ├── 0000
        ├── camid0_videoid2
            ├── seq0
                ├── human_crop_f11627.npz
                ├── human_crop_f11628.npz
                ├── human_crop_f11629.npz

The header of 2D poses TXT file is as follows:
orl_image_w,orl_image_h,nose_x,nose_y,nose_conf,left_eye_x,left_eye_y,left_eye_conf,right_eye_x,right_eye_y,right_eye_conf,left_ear_x,left_ear_y,left_ear_conf,right_ear_x,right_ear_y,right_ear_conf,left_shoulder_x,left_shoulder_y,left_shoulder_conf,right_shoulder_x,right_shoulder_y,right_shoulder_conf,left_elbow_x,left_elbow_y,left_elbow_conf,right_elbow_x,right_elbow_y,right_elbow_conf,left_wrist_x,left_wrist_y,left_wrist_conf,right_wrist_x,right_wrist_y,right_wrist_conf,left_hip_x,left_hip_y,left_hip_conf,right_hip_x,right_hip_y,right_hip_conf,left_knee_x,left_knee_y,left_knee_conf,right_knee_x,right_knee_y,right_knee_conf,left_ankle_x,left_ankle_y,left_ankle_conf,right_ankle_x,right_ankle_y,right_ankle_conf

The header of 3D SMPLs NPZ file is as follows:
    cam (3,)                  # 3 camera parameters of weak-perspective camera, (scale, tranlation_x, tranlation_y)
    pose (72,)               # 72 SMPL pose parameters.
    betas (10,)              # 10 SMPL shape parameters.
    j3d_all54 (54, 3)      # 3D keypoints coordinates regressed from the estimated body mesh.
    j3d_smpl24 (24, 3)  # 3D pose results in SMPL format
    j3d_spin24 (24, 3)   # 3D pose results in SPIN format
    j3d_op25 (25, 3)     # 3D pose results in Openpose format
    verts (6890, 3)        # 3D coordinates of 3D human mesh.
    pj2d (54, 2)            # 2D coordinates of 2D keypoints in padded input image.
    pj2d_org (54, 2)     # 2D coordinates of 2D keypoints in original input image.
    trans (3,)               # rough 3D translation converted from the estimated camera parameters.
    center_conf (1,)     # confidence value of the detected person on centermap.
You can parse the results from the saved dict (.npz) via:
    np.load('/path/to/*.npz',allow_pickle=True)['results'][()]
You can also learn more about SMPL by the URL:
    https://smpl.is.tue.mpg.de/

The Gait3D.json is rhe official split for TRAIN_SET, TEST_SET(GALLERY_SET) and PROBE_SET.

The Gait3D-pkls.zip file is our preprocessed PKL file. You can use it for research, or you can preprocess it yourself.