# iPanda50 中文文件名与划分清单对应

中文文件名本身可以用于 Ubuntu。`iPanda split entry cannot be resolved` 表示划分清单中的完整文件名在图像目录中找不到，且没有可用的显式对应关系；不表示应删除中文或丢弃图片。

此前本地核查发现 8 个文件的中文片段与清单不一致。迁移到服务器时，旧的 `iPanda50文件名对应.json` 可能没有复制，或实际解压文件名与旧机器不同。新的 `repair_ipanda_filenames.py` 可在服务器上扫描并生成与当地文件名对应的映射，不依赖 torch，也不修改图片或原始划分清单。

## 当前服务器命令

先把新增脚本 `repair_ipanda_filenames.py` 复制到服务器项目根目录，再逐行执行：

```bash
cd /home/haichao/ouyang/OG-ReID
python repair_ipanda_filenames.py --root /home/haichao/ouyang/OG-ReID/data/iPanda50
python prepare_data.py --config configs/data/source9.json --data-root /home/haichao/ouyang/OG-ReID/data --output /home/haichao/ouyang/OG-ReID/manifests/source9 --smoke
```

默认输出为 `/home/haichao/ouyang/OG-ReID/data/数据集核查/iPanda50文件名对应.json`。现有读取器会自动读取此位置，无需修改 `source9.json`。默认检查 split0 的 train/test 两份清单，参数 `--split-index` 可选择其他官方划分；`--output` 可指定其他映射文件位置，但自定义位置需要与读取器的 `options.filename_mapping` 一致。

成功输出包含 `exact_matches`、`mapped_entries`、`resolved_images` 和 `mapping_file`。原始数据不变时，split0 的全部 6,874 个图像条目都应得到对应关系，训练/测试仍为 4,106 / 2,768；具体映射条数取决于本机文件名差异。

## 匹配约束

优先使用完全一致的文件名，其次保留已有且有效的显式映射。只有这两种方式均不可用时，才按以下字段找候选：

- 身份前缀，并与实际身份目录一致，例如 `49`。
- 完整时间戳，例如 `20150303-110300`。
- 最末尾数字序号，例如 `1`。
- 相同扩展名。

例如 `49_20150303-110300_幼年_园润边挠痒边啃淼淼屁股_1.jpg` 只能对应同身份、同时间戳、同末尾序号的实际图像。另一个 `49_20150403-094000_..._1035.jpg` 是不同观测，不能拿来替代。

只有一个候选时才生成映射。零个候选、多个候选、跨身份对应、两个清单条目指向同一图像，都会报错并停止，保留原映射文件。这样不会通过猜图破坏训练/测试隔离。映射中记录实际路径、原清单文件名及 `match_method`，原始身份和拍摄分组仍由原清单定义。

## 验证范围

新增 13 项检查，覆盖中文保留、唯一匹配、身份/时间/序号约束、歧义拒绝、已有映射、迁移后失效映射重建、原图保护，以及生成表被现有读取器使用后图像数量、身份与训练/测试协议保持不变。当前完整 60 项检查通过。

最初的 60 项检查使用临时样例；随后已核对用户提供的真实 `49_yuanrun.zip` 和两份 split0 清单，结果如下。

## 用户附件的真实核验结果

提供的 49_yuanrun 包包含 58 张图片，对应 split0 的训练 34 张、测试 24 张。所有图片均通过压缩包 CRC 和完整图像解码检查。

ZIP 中未标记 UTF-8 的中文文件名按 GBK 读取后，有 50 个名称与清单完全一致；另外 8 个以乱码字符保存的名称不一致，训练 5 个、测试 3 个。这 8 个名称经过 Unicode NFC 规范化、CP1256 编码再按 GBK 解码，均能逐字还原成清单中的原中文名称。因此确认是文件名编码不一致，而非这些图片缺失或内容损坏。

已将真实文件按该 ZIP 的文件名编码读取到临时核查目录，运行原修复脚本生成 8 条唯一映射，再交给现有读取器，成功保留训练 34 条、查询 24 条、登记图库 34 条，没有丢图或改变身份。

可直接核对的产物：

- `logs/ipanda_filename_audit/iPanda50文件名对应.json`：8 条对应关系，可复制到服务器的默认映射位置。
- `logs/ipanda_filename_audit/文件名对应明细.csv`：原始清单名、实际文件名及所属划分。
- `logs/ipanda_filename_audit/核查结果.json`：输入文件哈希、图像数量、编码验证和读取器检查结果。

对应表适用于与附件保持相同文件名的目录；服务器解压方式导致名称不同的情况下，仍建议在服务器运行修复脚本，按实际目录重新核验。其余熊猫身份的图像未在本次附件中提供，仍由全量清单生成检查确认。
