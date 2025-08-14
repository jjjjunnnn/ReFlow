import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

# test 폴더 경로
test_dir = "test"

# subject 폴더 목록 가져오기
subject_folders = sorted([f for f in os.listdir(test_dir) if f.startswith("subject_")])
subject_idx = [0]
t1_slice_idx = [0]  # T1용 슬라이스 인덱스
flair_slice_idx = [0]  # FLAIR용 슬라이스 인덱스

# 현재 subject의 T1과 FLAIR 파일 로드
def load_subject_data(subject_idx):
    subject_folder = os.path.join(test_dir, subject_folders[subject_idx])
    files = os.listdir(subject_folder)
    
    # T1과 FLAIR 파일 찾기
    t1_file = None
    flair_file = None
    
    for file in files:
        if "brain" in file and (file.endswith(".nii") or file.endswith(".nii.gz")):
            t1_file = file
        elif "FLAIR" in file and (file.endswith(".nii") or file.endswith(".nii.gz")):
            flair_file = file
    
    if t1_file and flair_file:
        t1_path = os.path.join(subject_folder, t1_file)
        flair_path = os.path.join(subject_folder, flair_file)
        
        t1_data = nib.load(t1_path).get_fdata()
        flair_data = nib.load(flair_path).get_fdata()
        
        return t1_data, flair_data, t1_file, flair_file
    else:
        print(f"T1 또는 FLAIR 파일을 찾을 수 없습니다: {subject_folder}")
        return None, None, None, None

# 초기 데이터 로드
t1_volume, flair_volume, t1_filename, flair_filename = load_subject_data(subject_idx[0])
t1_slice_idx[0] = t1_volume.shape[2] // 2  # T1 중간 슬라이스부터 시작
flair_slice_idx[0] = flair_volume.shape[2] // 2  # FLAIR 중간 슬라이스부터 시작

# subplot 생성 (1행 2열)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

# 클릭된 축을 추적하는 변수
active_axis = 't1'  # 't1' 또는 'flair'

def normalize_slice(slice_data):
    """슬라이스를 0-1로 정규화"""
    min_val = slice_data.min()
    max_val = slice_data.max()
    if max_val > min_val:
        return (slice_data - min_val) / (max_val - min_val)
    else:
        return slice_data

def show():
    ax1.clear()
    ax2.clear()
    
    t1_z = t1_slice_idx[0]
    flair_z = flair_slice_idx[0]
    
    # T1 슬라이스
    t1_slice = t1_volume[:, :, t1_z]
    t1_normalized = normalize_slice(t1_slice)
    
    # FLAIR 슬라이스  
    flair_slice = flair_volume[:, :, flair_z]
    flair_normalized = normalize_slice(flair_slice)
    
    # T1 이미지 표시 (활성화된 축 표시)
    t1_title_color = 'red' if active_axis == 't1' else 'black'
    ax1.imshow(t1_normalized, cmap='gray')
    ax1.set_title(f"T1 - {t1_filename}\nSlice: {t1_z+1}/{t1_volume.shape[2]}", 
                  color=t1_title_color, fontweight='bold' if active_axis == 't1' else 'normal')
    ax1.axis('off')
    
    # FLAIR 이미지 표시 (활성화된 축 표시)
    flair_title_color = 'red' if active_axis == 'flair' else 'black'
    ax2.imshow(flair_normalized, cmap='gray')
    ax2.set_title(f"FLAIR - {flair_filename}\nSlice: {flair_z+1}/{flair_volume.shape[2]}", 
                  color=flair_title_color, fontweight='bold' if active_axis == 'flair' else 'normal')
    ax2.axis('off')
    
    # Subject 정보 전체 제목으로 표시
    fig.suptitle(f"Subject: {subject_folders[subject_idx[0]]} | Active: {active_axis.upper()}", 
                 fontsize=14, fontweight='bold')
    
    # 디버그 정보
    print(f"Subject: {subject_folders[subject_idx[0]]}")
    print(f"T1 Slice: {t1_z+1}/{t1_volume.shape[2]} - Min: {t1_slice.min():.3f}, Max: {t1_slice.max():.3f}")
    print(f"FLAIR Slice: {flair_z+1}/{flair_volume.shape[2]} - Min: {flair_slice.min():.3f}, Max: {flair_slice.max():.3f}")
    print(f"Active axis: {active_axis}")
    
    plt.tight_layout()
    plt.draw()

def on_click(event):
    """클릭으로 활성 축 변경"""
    global active_axis
    if event.inaxes == ax1:
        active_axis = 't1'
    elif event.inaxes == ax2:
        active_axis = 'flair'
    show()

def on_scroll(event):
    """마우스 휠로 활성 축의 슬라이스 조절"""
    global active_axis
    
    if active_axis == 't1':
        if event.button == 'up':
            t1_slice_idx[0] = (t1_slice_idx[0] + 1) % t1_volume.shape[2]
        elif event.button == 'down':
            t1_slice_idx[0] = (t1_slice_idx[0] - 1) % t1_volume.shape[2]
    else:  # flair
        if event.button == 'up':
            flair_slice_idx[0] = (flair_slice_idx[0] + 1) % flair_volume.shape[2]
        elif event.button == 'down':
            flair_slice_idx[0] = (flair_slice_idx[0] - 1) % flair_volume.shape[2]
    
    show()

def on_key(event):
    """방향키로 subject 조절, 좌우키로 활성 축 변경"""
    global t1_volume, flair_volume, t1_filename, flair_filename, active_axis
    
    if event.key == 'up':
        subject_idx[0] = (subject_idx[0] + 1) % len(subject_folders)
        # 새로운 subject 데이터 로드
        t1_volume, flair_volume, t1_filename, flair_filename = load_subject_data(subject_idx[0])
        
        if t1_volume is not None and flair_volume is not None:
            t1_slice_idx[0] = t1_volume.shape[2] // 2
            flair_slice_idx[0] = flair_volume.shape[2] // 2
            show()
            
    elif event.key == 'down':
        subject_idx[0] = (subject_idx[0] - 1) % len(subject_folders)
        # 새로운 subject 데이터 로드
        t1_volume, flair_volume, t1_filename, flair_filename = load_subject_data(subject_idx[0])
        
        if t1_volume is not None and flair_volume is not None:
            t1_slice_idx[0] = t1_volume.shape[2] // 2
            flair_slice_idx[0] = flair_volume.shape[2] // 2
            show()
            
    elif event.key == 'left':
        active_axis = 't1'
        show()
        
    elif event.key == 'right':
        active_axis = 'flair'
        show()

# 이벤트 연결
fig.canvas.mpl_connect('scroll_event', on_scroll)
fig.canvas.mpl_connect('key_press_event', on_key)
fig.canvas.mpl_connect('button_press_event', on_click)

print(f"총 {len(subject_folders)}개의 subject가 발견되었습니다:")
for i, folder in enumerate(subject_folders):
    print(f"  {i}: {folder}")
print("\n사용법:")
print("- 방향키 ↑↓: Subject 변경")
print("- 방향키 ←→: 활성 이미지 변경 (T1 ↔ FLAIR)")
print("- 마우스 클릭: 활성 이미지 변경")
print("- 마우스 휠: 활성 이미지의 슬라이스 변경")
print("- 빨간색 제목: 현재 활성 이미지")

show()
plt.show()