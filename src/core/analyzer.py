


class SmartApparelAnalyzer:

    pass



# python grounded_sam_demo.py \
#   --config GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
#   --grounded_checkpoint groundingdino_swint_ogc.pth \
#   --sam_checkpoint sam_vit_h_4b8939.pth \
#   --input_image assets/1_2.jpg \
#   --output_dir "my_output" \
#   --box_threshold 0.3 \
#   --text_threshold 0.25 \
#   --text_prompt "clothes" \
#   --device "cpu"
#   --device "cuda:0"

# python grounded_sam_demo.py \
#   --config GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
#   --grounded_checkpoint groundingdino_swint_ogc.pth \
#   --sam_checkpoint sam_vit_h_4b8939.pth \
#   --input_image assets/1_2.jpg \
#   --output_dir "my_output" \
#   --box_threshold 0.3 \
#   --text_threshold 0.25 \
#   --text_prompt "white shirt . black jacket . black coat" \
#   --device "cpu"