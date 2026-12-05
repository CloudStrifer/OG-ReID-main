
import logging
logger = logging.getLogger(__name__)

import glob
import pathlib
import re
import os
import json
import os.path as osp
from collections import defaultdict

from .bases import BaseImageDataset





class GZGC(BaseImageDataset):
    dataset_name = ""

    def __init__(self, root="", verbose=True, pid_begin=0, **kwargs):
        super(GZGC, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_name)

        self.train_dir = self.query_dir = self.gallery_dir = self.dataset_dir

        self.pid_begin = pid_begin
        self.camid = defaultdict(int)

        train = query = gallery = self._process_dir(self.query_dir)

        if verbose:
            logger.info(f"=> {self.dataset_name} dataset loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train, self.query, self.gallery = train, query, gallery
        (
            self.num_train_pids,
            self.num_train_imgs,
            self.num_train_cams,
            self.num_train_vids,
        ) = self.get_imagedata_info(self.train)
        (
            self.num_query_pids,
            self.num_query_imgs,
            self.num_query_cams,
            self.num_query_vids,
        ) = self.get_imagedata_info(self.query)
        (
            self.num_gallery_pids,
            self.num_gallery_imgs,
            self.num_gallery_cams,
            self.num_gallery_vids,
        ) = self.get_imagedata_info(self.gallery)

    def _process_dir(self, dir_path):
        """
        遍历 dir_path，收集 .jpg，解析出 (pid, camid)。
        - 兼容两种路径结构：
          A: .../<domain>/(train|test)/<file>.jpg
          B: .../<domain>_<split>/<file>.jpg      例如 giraffe_test/xxx.jpg
        - 去掉文件名中可能存在的摄像头后缀（如 *_c1s1...），但不强依赖
        """
        img_paths = []
        for root, dirs, files in os.walk(dir_path, followlinks=True):
            for filename in files:
                if filename.lower().endswith(".jpg"):
                    img_paths.append(str(pathlib.Path(root) / filename))
        img_paths.sort()


        def parse_pid_from_path(p: str):
            """
            返回 (pid_key, domain_name)
            pid_key 用于重标；domain_name 仅用于 debug
            """
            pp = pathlib.Path(p)
            fname = pp.stem
            parent = pp.parent.name
            grand = pp.parent.parent.name if pp.parent.parent is not None else ""


            if parent in ("train", "test"):
                domain = grand
                split = parent
            else:


                m = re.match(r"^(?P<dom>.+)_(?P<split>train|test)$", parent, flags=re.IGNORECASE)
                if m:
                    domain = m.group("dom")
                    split = m.group("split").lower()
                else:

                    domain = parent
                    split = "unknown"


            fname_core = re.sub(r"_c\d.*$", "", fname)


            pid_key = f"{domain}/{split}/{fname_core}"
            return pid_key, domain

        pid_container = []
        non_match_samples = []

        for img_path in img_paths:
            try:
                pid_key, _ = parse_pid_from_path(img_path)
                pid_container.append(pid_key)
            except Exception:
                non_match_samples.append(img_path)

        if non_match_samples:
            logger.info("[GZGC][WARN] Failed to parse some paths, show a few examples:")
            for x in non_match_samples[:10]:
                logger.debug("   ", x)


        pid_container = list(sorted(set(pid_container)))
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        data = []
        for img_path in img_paths:
            try:
                pid_key, _ = parse_pid_from_path(img_path)
            except Exception:

                continue

            pid = pid2label[pid_key]

            self.camid[pid] += 1
            data.append((img_path, self.pid_begin + pid, self.camid[pid], 0))

        if len(data) == 0:
            raise RuntimeError(f"[GZGC] No valid images parsed under {dir_path}. Check your directory structure.")

        return data