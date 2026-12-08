import os, urllib.request
os.environ['HF_HOME'] = './third_party/vlfm/data/hf_cache'
os.makedirs('./third_party/vlfm/data/hf_cache', exist_ok=True)

import torch, habitat_sim, transformers, mobile_sam, open3d
from vlfm.mapping.obstacle_map import ObstacleMap
from vlfm.mapping.value_map import ValueMap
from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
from vlfm.policy.utils.acyclic_enforcer import AcyclicEnforcer
print('ALL VLFM IMPORTS OK:', torch.__version__, 'CUDA:', torch.cuda.is_available(), flush=True)

sam_path = './third_party/vlfm/data/mobile_sam.pt'
if not os.path.exists(sam_path):
    url = 'https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt'
    print('Downloading mobile_sam.pt...', flush=True)
    urllib.request.urlretrieve(url, sam_path)
print('mobile_sam.pt size:', os.path.getsize(sam_path), flush=True)

from transformers import AutoProcessor, Blip2ForImageTextRetrieval, AutoModelForZeroShotObjectDetection
print('Downloading IDEA-Research/grounding-dino-base...', flush=True)
AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-base')
AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-base')
print('GroundingDINO cached!', flush=True)

print('Downloading Salesforce/blip2-itm-vit-g...', flush=True)
AutoProcessor.from_pretrained('Salesforce/blip2-itm-vit-g')
Blip2ForImageTextRetrieval.from_pretrained('Salesforce/blip2-itm-vit-g')
print('BLIP-2 ITM cached!', flush=True)
