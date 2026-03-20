import os
import shutil
import random
from pathlib import Path


def ori_group_split(src_dir, dest_root, images_per_folder=100):
    """原始数据随机分组，每组≤100张图片
    ./ori_check-in_data
        xxx.jpg
    ↓
    ./ori_group_check-in_data
        |- 1
            xxx.jpg
        |- 2
    """

    # 获取所有 jpg 图片路径
    image_extensions = ('.jpg', '.jpeg', '.JPG', '.JPEG')
    image_files = [f for f in os.listdir(src_dir) if f.lower().endswith(image_extensions)]
    image_files.sort()  # 排序确保图片顺序是固定的

    total_images = len(image_files)
    print(f"检测到总图片数: {total_images}")

    # 分发图片
    for i in range(0, total_images, images_per_folder):
        # 计算当前是第几个文件夹 (从 1 开始)
        folder_idx = (i // images_per_folder) + 1
        target_folder = os.path.join(dest_root, str(folder_idx))

        # 如果目标文件夹不存在则创建
        if not os.path.exists(target_folder):
            os.makedirs(target_folder)

        # 取出当前组的 100 张图片
        batch = image_files[i : i + images_per_folder]

        for file_name in batch:
            src_path = os.path.join(src_dir, file_name)
            dest_path = os.path.join(target_folder, file_name)

            # 使用 copy2 可以保留原始文件的元数据（如修改日期）
            # 如果你想移动文件而非复制，请改用 shutil.move
            shutil.copy2(src_path, dest_path)

        print(f"文件夹 {folder_idx}/ 已处理: 存放 {len(batch)} 张图片")

    print("\n任务完成！")



def ori_match_data(src_dir_img, src_dir_txt, dest_root):
    """将图片和标注后的TXT对应, 修正label。
    label为:
    0: id_card
    1: person

    存放形如:
    ./ori_group_check-in_data_match
        |- 268
            |- images
                xxx.jpg
            |- labesl
                xxx.txt
    """

    # 提取子文件夹名（例如 '268'）
    sub_folder_name = Path(src_dir_img).name

    # 定义目标路径
    dest_images_dir = Path(dest_root) / sub_folder_name / "images"
    dest_labels_dir = Path(dest_root) / sub_folder_name / "labels"

    # 创建目标目录
    dest_images_dir.mkdir(parents=True, exist_ok=True)
    dest_labels_dir.mkdir(parents=True, exist_ok=True)

    # 获取所有图片和 TXT 的基础文件名（不含后缀）
    # 考虑了 .jpg, .png 等多种格式
    img_extensions = ('.jpg', '.jpeg', '.png', '.JPG', '.PNG')

    # 获取图片目录下所有的图片文件名（键为不带后缀的名字，值为全名）
    img_dict = {f.stem: f.name for f in Path(src_dir_img).iterdir() if f.suffix.lower() in img_extensions}
    # 获取标注目录下所有的 txt 文件名（键为不带后缀的名字）
    txt_set = {f.stem for f in Path(src_dir_txt).iterdir() if f.suffix.lower() == '.txt'}

    # 寻找交集（匹配成功的对）
    matched_names = set(img_dict.keys()) & txt_set

    print(f"--- 正在处理目录: {sub_folder_name} ---")
    print(f"总图片数: {len(img_dict)}, 总标注数: {len(txt_set)}")
    print(f"匹配成功的对数: {len(matched_names)}")

    # 修正label
    gt_class_dict = {0: "id_card", 1: "person"}
    with open(Path(src_dir_txt) / "classes.txt", 'r', encoding='utf-8') as f:
        class_names = [line.strip() for line in f if line.strip()]

    class_dict = {i: name for i, name in enumerate(class_names)}

    if class_dict == gt_class_dict:
        print("类别名匹配成功, 无需修正")
    else:
        print("类别名匹配失败, 需要修正")
        print(f"当前类别名: {class_dict}")
        print(f"正确类别名: {gt_class_dict}")

        # txt中需修改的对应关系
        class_to_idx = {v: k for k, v in class_dict.items()}
        cur_person_idx =class_to_idx["person"]
        cur_idcard_idx = class_to_idx["id_card"]

        for name in matched_names:

            new_class_bbox = []
            with open(Path(src_dir_txt) / f"{name}.txt", 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()

                    old_idx = parts[0]

                    if old_idx == str(cur_person_idx):
                        parts[0] = "1"
                    elif old_idx == str(cur_idcard_idx):
                        parts[0] = "0"

                    new_class_bbox.append(" ".join(parts))

            with open(Path(src_dir_txt) / f"{name}.txt", 'w', encoding='utf-8') as f:
                f.write("\n".join(new_class_bbox))

        with open(Path(src_dir_txt) / "classes.txt", 'w', encoding='utf-8') as f:
            f.write("\n".join(gt_class_dict.values()))

    # 执行复制操作
    count = 0
    for name in matched_names:
        # 复制图片
        img_src = Path(src_dir_img) / img_dict[name]
        img_dest = dest_images_dir / img_dict[name]
        shutil.copy2(img_src, img_dest)

        # 复制对应的 TXT
        txt_src = Path(src_dir_txt) / f"{name}.txt"
        txt_dest = dest_labels_dir / f"{name}.txt"
        shutil.copy2(txt_src, txt_dest)

        count += 1

    print(f"成功导出到: {Path(dest_root) / sub_folder_name}")
    print(f"实际清理掉无效图片数: {len(img_dict) - len(matched_names)}")

    shutil.copy2(Path(src_dir_txt) / "classes.txt", dest_labels_dir)



def gen_train_data(match_dir, dest, split_ratio=[0.8, 0.1, 0.1]):
    """生成训练数据 (需手动配置 yaml)
    ./dest
        |- images
            |- train
            |- val
            |- test
        |- labels
            |- train
            |- val
            |- test
    """

    sets = ['train', 'val', 'test']
    for s in sets:
        (Path(dest) / "images" / s).mkdir(parents=True, exist_ok=True)
        (Path(dest) / "labels" / s).mkdir(parents=True, exist_ok=True)

    # 收集所有匹配对: (image_path, label_path)
    all_data_pairs = []
    sub_folders = [f for f in Path(match_dir).iterdir() if f.is_dir()]

    for sub in sub_folders:
        img_dir = sub / "images"
        lbl_dir = sub / "labels"

        if not img_dir.exists() or not lbl_dir.exists():
            continue

        # 获取该文件夹下所有的图片名（不带后缀）
        img_files = {f.stem: f for f in img_dir.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png')}

        for stem, img_path in img_files.items():
            lbl_path = lbl_dir / f"{stem}.txt"
            if lbl_path.exists():
                all_data_pairs.append((img_path, lbl_path))

    # shuffle
    random.seed(59)
    random.shuffle(all_data_pairs)

    # 计算切分索引
    total = len(all_data_pairs)
    train_count = int(total * split_ratio[0])
    val_count = int(total * split_ratio[1])
    test_count = total - train_count - val_count

    print(f"检测到总有效对数: {len(all_data_pairs)}")
    print("train_count: ", train_count)
    print("val_count: ", val_count)
    print("test_count: ", test_count)

    train_data = all_data_pairs[:train_count]
    val_data = all_data_pairs[train_count : train_count + val_count]
    test_data = all_data_pairs[train_count + val_count:]

    data_groups = {
        'train': train_data,
        'val': val_data,
        'test': test_data
    }

    print(f"--- 数据分配报告 ---")
    for set_name, pairs in data_groups.items():
        for img_p, lbl_p in pairs:
            shutil.copy2(img_p, Path(dest) / "images" / set_name / img_p.name)
            shutil.copy2(lbl_p, Path(dest) / "labels" / set_name / lbl_p.name)
        print(f"{set_name.capitalize()}: {len(pairs)} 对")



def split_background(ori_group_data, ori_group_data_label, train_data, output_dir, rate=0.1, is_move=False):
    """将背景图放入到训练集里，并创建对应空txt

    Args:
        ori_group_data: 源数据目录
        ori_group_data_label: 已标注数据目录
        train_data: 训练集目录
        output_dir: 输出目录
        rate: 占训练集的比例
        is_move: 手动过一遍之后, 是否要将 output_dir 移动到 train_data
    """

    ori_group_path = Path(ori_group_data)
    label_group_path = Path(ori_group_data_label)
    train_path = Path(train_data)
    output_path = Path(output_dir)

    # 支持的图片后缀
    img_suffixes = ('.jpg', '.jpeg', '.png')

    if is_move:
        # 将 output_dir 的图片拷贝到 train_data 当中
        print(f"[INFO] 正在将 {output_path} 中的背景图合并至 {train_path}...")
        if not output_path.exists():
            print(f"[ERROR] 目录 {output_path} 不存在，请先执行筛选模式。")
            return

        bg_images = [f for f in output_path.iterdir() if f.suffix.lower() in img_suffixes]
        for img in bg_images:
            # 拷贝图片到训练集
            shutil.copy(img, train_path / img.name)

            # 同时创建空的 txt 标签文件（符合 YOLO 训练规范）
            empty_txt = train_path.parent.parent / Path("labels/train") / f"{img.stem}.txt"
            empty_txt.touch()

        print(f"[SUCCESS] 已合并 {len(bg_images)} 张背景图至训练集")

    else:
        # 筛选出背景图，拷贝到 output_dir 当中
        print(f"[INFO] 开始筛选背景图（目标比例: {rate*100}%）...")
        output_path.mkdir(parents=True, exist_ok=True)

        existing_train_imgs = [f for f in train_path.iterdir() if f.suffix.lower() in img_suffixes]
        target_count = int(len(existing_train_imgs) * rate)
        print(f"[DEBUG] 当前训练集图片数: {len(existing_train_imgs)}, 计划筛选背景图数: {target_count}")

        # 遍历子文件夹匹配
        all_background_list = []

        # 遍历 ori_group_data 下的所有子文件夹 (1, 2, 3...)
        for sub_dir in [d for d in ori_group_path.iterdir() if d.is_dir()]:
            # 找到对应的标签子文件夹
            cor_label_dir = label_group_path / sub_dir.name

            if not cor_label_dir.exists():
                # # 如果整个标签子文件夹都不存在，该目录下所有图都是背景图
                # imgs = [f for f in sub_dir.iterdir() if f.suffix.lower() in img_suffixes]
                # all_background_list.extend(imgs)
                continue

            # 正常比对：获取该子目录下所有图片
            for img_p in [f for f in sub_dir.iterdir() if f.suffix.lower() in img_suffixes]:
                # 检查对应的 .txt 是否存在
                txt_p = cor_label_dir / f"{img_p.stem}.txt"
                if not txt_p.exists():
                    all_background_list.append(img_p)

        # print(f"[DEBUG] 全量背景图库中共发现 {len(all_background_list)} 张可用图片。")
        print(f"[DEBUG] 已标注数据中共发现 {len(all_background_list)} 张可用背景图片。")

        # 根据比例随机采样并拷贝
        if len(all_background_list) > 0:
            # 防止采样数超过实际拥有数
            final_sample_count = min(target_count, len(all_background_list))
            sampled_imgs = random.sample(all_background_list, final_sample_count)

            for img in sampled_imgs:
                # 为了防止不同子文件夹有同名文件，拷贝时加上子文件夹前缀
                new_name = f"{img.parent.name}_{img.name}"
                shutil.copy(img, output_path / new_name)

            print(f"[SUCCESS] 已将 {len(sampled_imgs)} 张背景图筛选至 {output_path}。")
        else:
            print("[WARN] 未发现任何背景图，请检查数据路径。")



if __name__ == '__main__':
    """
    """

    """ ========== step1: 将原数据划分成一个个的小文件夹 ========== """
    # ori_group_split("/Users/wangguisen/Documents/work_space/python/DTZN/外访/检测/ori_check-in_data",
    #                 "/Users/wangguisen/Documents/work_space/python/DTZN/外访/检测/ori_group_check-in_data",
    #                 100)

    """ ========== step2: 将图片和标注后的TXT对应, 修正label ========== """
    # src_img = "/Users/wangguisen/Documents/work_space/python/DTZN/外访/检测/ori_group_check-in_data/{}"
    # src_txt = "/Users/wangguisen/Documents/work_space/python/DTZN/外访/检测/ori_group_check-in_data_label/{}"
    # dest = "/Users/wangguisen/Documents/work_space/python/DTZN/外访/检测/ori_group_check-in_data_match"

    # # # ori_match_data(src_img.format("262"),
    # # #                src_txt.format("262"),
    # # #                dest)

    # for idx in list(range(1, 31)) + list(range(100, 172)) + list(range(260, 269)):
    #     ori_match_data(src_img.format(idx),
    #                src_txt.format(idx),
    #                dest)

    """ ========== step3: 生成训练数据 (需手动配置 yaml) ========== """
    # match_data = "/Users/wangguisen/Documents/work_space/python/DTZN/外访/检测/ori_group_check-in_data_match"
    # dest = "/Users/wangguisen/Documents/work_space/python/DTZN/外访/检测/{}"

    # # gen_train_data(match_data, dest.format("check-in_data_1"), split_ratio=[0.9, 0.05, 0.05])
    # gen_train_data(match_data, dest.format("check-in_data_2"), split_ratio=[0.9, 0.05, 0.05])


    """ ========== step4: 训练集中融入背景图 ========== """
    ori_group_data = "/Users/wangguisen/Documents/work_space/python/DTZN/外访/检测/ori_group_check-in_data"
    ori_group_data_label = "/Users/wangguisen/Documents/work_space/python/DTZN/外访/检测/ori_group_check-in_data_label"
    output_dir = "/Users/wangguisen/Documents/work_space/python/DTZN/外访/检测/ori_background_data"

    # train_data = "/Users/wangguisen/Documents/work_space/python/DTZN/外访/检测/check-in_data_1/images/train"
    # split_background(ori_group_data, ori_group_data_label, train_data, output_dir, rate=0.1, is_move=False)   # 筛出背景图

    train_data = "/Users/wangguisen/Documents/work_space/python/DTZN/外访/检测/check-in_data_2/images/train"     # copy check-in_data_1
    split_background(ori_group_data, ori_group_data_label, train_data, output_dir, rate=0.1, is_move=True)      # 拷贝至训练集

