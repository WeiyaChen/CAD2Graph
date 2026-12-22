"""Human-readable acceptance report and visual contact sheets; no experiments."""
from pathlib import Path
import sys as _layout_sys
_layout_sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.dataset.layout import DATA_ROOT, PROJECT_ROOT, WORKSPACE_ROOT, resolve_source
from collections import Counter, defaultdict
import hashlib, html, json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon as PatchPolygon

ROOT = DATA_ROOT / "cad_dataset_v2"
def load(rel):return json.loads((ROOT/rel).read_text(encoding='utf-8'))

def preview(manifest,audits):
    bypath={Path(a['path']).as_posix():a for a in audits}
    groups=defaultdict(list)
    for r in manifest:groups[r['source_person']].append(r)
    links=[]
    for group,records in groups.items():
        first = records[0]
        slug = first['drawing_id'].split('_1t')[0] if first['kind'] == 'candidate_new' else 'legacy40'
        if not slug or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in slug):
            raise ValueError('Invalid source ID')
        records.sort(key=lambda r:(r['family_units_per_core_from_filename'],r['source_index']))
        nrows=(len(records)+4)//5
        fig,axes=plt.subplots(nrows,5,figsize=(15,3.0*nrows),squeeze=False)
        for ax in axes.flat:ax.set_visible(False)
        for ax,r in zip(axes.flat,records):
            ax.set_visible(True)
            a=bypath[Path(r['converted_dxf']).as_posix()]
            seg=load(a['geometry_cache'])
            # Cache coordinates have the non-GT bbox minimum subtracted.
            dx,dy=a['geometry_bbox'][:2]
            ax.add_collection(LineCollection([[(s[0],s[1]),(s[2],s[3])] for s in seg],colors='#8c9299',linewidths=0.22))
            for feature in load('annotations/'+r['drawing_id']+'.geojson')['features']:
                if not feature['geometry']:continue
                pts=[(x-dx,y-dy) for x,y in feature['geometry']['coordinates'][0]]
                good=feature['properties']['valid']
                ax.add_patch(PatchPolygon(pts,closed=True,facecolor='#19a085' if good else '#d53333',alpha=0.16,edgecolor='#17836f' if good else '#d53333',linewidth=0.4))
            ax.autoscale_view();ax.set_aspect('equal');ax.axis('off')
            flag=' *' if r['quality_flags'] else ''
            ax.set_title(r['drawing_id']+flag+'\n'+str(r['room_count'])+' rooms',fontsize=8)
        fig.suptitle(slug+' | gray: non-GT linework; green: valid GT; red: invalid GT; *: review flags',fontsize=12)
        fig.tight_layout(rect=(0,0,1,0.98))
        p=ROOT/'reports/previews'/f'{slug}.png';p.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(p,dpi=130)
        links.append((group+'（整图）','previews/'+slug+'.png'))
        for ax,r in zip(axes.flat,records):
            a=bypath[Path(r['converted_dxf']).as_posix()]
            bounds=[room['bbox'] for room in a['rooms'] if room.get('bbox')]
            if bounds:
                dx,dy=a['geometry_bbox'][:2]
                x0=min(b[0] for b in bounds)-dx;y0=min(b[1] for b in bounds)-dy
                x1=max(b[2] for b in bounds)-dx;y1=max(b[3] for b in bounds)-dy
                pad=max(x1-x0,y1-y0)*0.08
                ax.set_xlim(x0-pad,x1+pad);ax.set_ylim(y0-pad,y1+pad)
        fig.suptitle(slug+' | viewport focused on room annotations; DXF files are not cropped',fontsize=12)
        fig.savefig(ROOT/'reports/previews'/f'{slug}_focus.png',dpi=130)
        plt.close(fig)
        links.append((group+'（标注区域，仅调整预览视窗）','previews/'+slug+'_focus.png'))
    return links

def render(manifest,audits,links):
    s=load('reports/acceptance_summary.json');comparisons=load('reports/legacy_comparison.json');dups=load('reports/duplicates.json')
    flags=Counter(x for r in manifest for x in r['quality_flags'])
    old_same_raw=sum(r['original_vs_experiment_raw']['same_absolute_linework'] for r in comparisons)
    old_same_ann=sum(r['original_vs_experiment_annotated']['same_absolute_linework'] for r in comparisons)
    revision_same_raw=sum(r['revision_vs_experiment_raw']['same_absolute_linework'] for r in comparisons)
    bypath={Path(a['path']).as_posix():a for a in audits}
    unmapped=Counter();source_unknown=Counter()
    for r in manifest:
        a=bypath[Path(r['converted_dxf']).as_posix()]
        source_unknown.update(a['unknown_gt_layers'])
    from finalize_dataset import semantic
    unmapped.update({k:v for k,v in source_unknown.items() if semantic(k)=='Unknown'})
    ref=s['legacy_6suite_5']
    door=s.get('door_audit',{})
    revised6=load('annotations/6suite (5).geojson')
    revised6_rounded_invalid=sum(not f['properties']['valid_after_integer_rounding'] for f in revised6['features'])
    source_rows=[]
    for source in dict.fromkeys(r['source_person'] for r in manifest):
        group=[r for r in manifest if r['source_person']==source]
        source_rows.append(f"| {source} | {len(group)} | {sum(r['invalid_after_integer_rounding']>0 for r in group)} | {sum(r['invalid_after_integer_rounding'] for r in group)} | {sum('large_geometry_extent_outside_annotated_plan' in r['quality_flags'] for r in group)} |")
    source_table='\n'.join(source_rows)
    body=f'''# CAD 数据集 v2 整理与验收报告

本次完成来源归档、编号与配对、140 个 DWG 转 DXF、标注检查和旧版比较。没有划分训练/验证/测试集，没有启动模型或评测实验，也没有覆盖源文件或 CAD2Graph 原目录。

## 数量与文件

| 项目 | 数量 |
|---|---:|
| 本批候选图纸 | {s['drawings']} |
| 对应旧样本的候选修订 | {s['revised_legacy']} |
| 候选新增（未经来源独立性确认） | {s['candidate_new']} |
| 成功构建并重新读取校验的 raw / annotated 配对 | {s['pair_build_ok']} |
| 标注房间多边形候选 | {s['status_counts']['rooms']} |
| 未检出标注/几何复核项的图纸 | {s['status_counts'].get('automated_checks_passed',0)} |
| 带复核项的图纸 | {s['status_counts'].get('needs_review',0)} |

`metadata/manifest.csv` 为 Excel 可直接打开的 UTF-8 BOM 清单，含来源、原文件名、ID、哈希、户型家族、原始/标注配对路径、检查状态。`split` 全部留空。旧40张沿用编号；新增按 liu/peng/wang/dong + 1t家族 + 三位序号编号。家族取自文件名，未额外推断楼栋或项目关系。

## 数据组织与处理规则

- `sources/dwg/`：本批140个DWG的校验副本。
- `sources/legacy/experiment_baseline/`：当前实验输入的40张原图、40张标注。
- `sources/legacy/original_dataset/`：cad_dataset 中40张原图、40张标注。
- `converted/`：LibreDWG 0.14 转出的未改写DXF，转换日志、程序及来源哈希均保留。
- `annotated/`：保留原图层名称与标注几何，应用 ezdxf 记录的DXF结构引用修复后保存。未自动修复自交轮廓、未重新绘制标注。
- `raw/`：与 annotated 同坐标、同建筑几何的派生输入，清除模型空间、图纸空间、块定义和块属性中的 GT_* 实体及GT图层。仅依据 GT_* 约定去标注；未知的非GT标注仍需人工复核。
- `annotations/`：房间标注的GeoJSON检查副本，使用CAD原始坐标（不代表经纬度）；原图层与数据集语义映射均记录。无效轮廓仍保留并标记，未修形。

raw 统一从本批修订/新增DXF派生，避免把旧原图误配给变更后的标注；旧原图在来源快照内完整保留。

## 标注质量

发现 **{s['invalid_room_polygons']} 个无效/退化房间轮廓，涉及 {s['drawings_with_invalid_rooms']} 张图**；另有 **{s['open_room_polylines']} 个未设置闭合标志的轮廓，涉及 {s['drawings_with_open_rooms']} 张图**。两类可能重叠，明细见 `reports/room_issues.csv` 与 JSON（含实体 handle、图层、问题原因）。优先复核清单为 `reports/priority_room_issues.csv`，包含取整后仍无效、未识别语义或含曲线弧度的候选。未设置闭合标志与几何端点已重合的情况仍需区分，不能把此数量直接当作漏画边界数。

以1图纸单位的整数精度做**诊断比较**后，仍有 **{s['invalid_after_integer_rounding']} 个无效/退化候选，涉及 {s['drawings_invalid_after_integer_rounding']} 张图**。此取整只用于识别数值精度影响，没有写回DXF，也未模拟运行时平移基准，不代表最终GT生成结果。未设闭合标志且首末点距离大于1个图纸单位的候选为 {s['open_with_gap_gt_1']} 个。原始精度与取整后的问题需区别处理，不把全部原始自交都视作严重绘图错误。

**整图范围异常候选：{s['drawings_large_geometry_extent']} 张。** 非GT线段范围在宽或高上超过房间标注整体范围2倍，代表文件可能保留远处其他图形，或标注只覆盖部分内容。实际预览已发现此类情况。仅标记，不自动删除或裁剪；裁掉什么会改变输入内容，须结合整图/标注区域预览复核。`manifest` 中记录两种bbox及尺寸比值。

门标注共 **{door.get('door_entities',0)} 个**；其中 **{door.get('width_compatibility_review_count',0)} 个**存在当前GT构建器的门宽计算兼容问题，涉及 **{door.get('affected_drawings',0)} 张图**（直线/退化轮廓或旧式POLYLINE）。见 `reports/door_issues.csv`。此项检查不覆盖门与房间的拓扑匹配准确性。

标注语义采用当前项目映射，加数据集内独立记录的别名：公共走道/公共过道/公区走道 → PublicCorridor；储藏室 → StorageRoom；水电机房 → EquipmentRoom，保留合并机房含义，不拆猜水机房/电机房。这些扩展**没有修改项目当前运行配置**，以后接入实验时需要使用同一映射。

当前程序未覆盖的原图层及实体数：`{json.dumps(dict(source_unknown),ensure_ascii=False)}`。

应用上述数据集映射后仍无法识别的图层及实体数：`{json.dumps(dict(unmapped),ensure_ascii=False)}`。

单位字段分布（DXF INSUNITS）：`{json.dumps(s['insunits_counts'],ensure_ascii=False)}`。0表示未声明单位；本次保持原数值、不缩放。面积与长度暂不作为已验收的平方米/米结果，后续需确认原图按毫米绘制的约定。

各类复核项涉及图纸数：`{json.dumps(dict(flags),ensure_ascii=False)}`。

| 来源 | 图纸数 | 整数精度诊断后仍有无效房间的图纸 | 对应无效候选数 | 整图范围异常候选 |
|---|---:|---:|---:|---:|
{source_table}

## 旧40张版本核对

两份旧数据的对应文件哈希不同。进一步比较非GT建筑线段后：

- cad_dataset 与当前实验原图：{old_same_raw}/40 对绝对坐标线段签名一致。
- cad_dataset 与当前实验标注图的非GT线段：{old_same_ann}/40 对一致。
- 本批修订图与当前实验原图：{revision_same_raw}/40 对一致。

上述为去掉文字、填充、尺寸标注后的线段比较，不表示文件或全部实体相同。逐图房间数量、几何签名和线段覆盖差异见 `reports/legacy_comparison.json`。

`6suite (5)`：当前实验标注DXF含 {ref['rooms_experiment_baseline']} 个房间候选，本批修订含 **{ref['rooms_revision']} 个**，其中原始精度下 {ref['invalid_rooms_revision']} 个无效，整数精度诊断后仍有 **{revised6_rounded_invalid} 个**无效候选。旧版空GT JSON-LD的排除理由不能原样套用到新版；是否正式可评，还需完成标注复核和之后的GT生成检查。本次没有重生成实验GT或更改旧评测排除清单。

## 重复与近重复

相同线段签名分组：{len(dups['same_linework_groups'])} 组；近重复候选：{len(dups['near_duplicate_candidates'])} 对。保留全部来源和标注，不自动删除，也不把不同整理者直接视作不同项目。**近重复检测包含整张模型空间的图形；共用的远处其他图形也会推高相似度，103对候选不能直接当作103对重复户型。** 后续清理出目标户型后应再复核重复关系。

检测使用非GT线段，曲线按2个图纸单位离散，坐标精确到0.001，归一化平移；排除文字、填充与尺寸。候选门槛为线段集合Jaccard≥0.60，或较小图覆盖≥0.85且Jaccard≥0.30。此方法不能穷尽旋转、缩放、局部修改或同项目不同楼层的关系，不能据此保证独立性。完整分组及数值见 `reports/duplicates.json`。

## 验收结论与后续

文件归档、编号、DWG转换与raw/annotated分离已完成；标注是否可直接用于正式实验，以逐图质量标志和复核结果为准。当前阶段不宣称140张全部标注合格，也不宣称候选新增100张全部独立。

交付技术核验通过：300份来源文件的哈希与整理前一致，300份归档副本校验一致，280个输出DXF哈希和140个唯一ID已核对，140份raw均未检出GT_*实体。详见 `reports/delivery_verification.json`。这不替代标注语义、几何和拓扑的人工验收。

请先查看问题清单和预览，再决定如何处理有问题的标注、重复关系和单位约定。训练/验证/测试划分保持未设置，按用户后续决定执行。

## 可视化预览

灰色为非GT建筑线段（**含关闭/冻结图层，用于诊断整图范围，不等同CAD可见效果**），绿色为原始精度下有效房间轮廓，红色为原始精度下无效房间轮廓；星号表示有复核项。每组同时提供整图和标注区域预览，后者只调整显示视窗，没有裁改DXF。部分远处图形在关闭/冻结图层中，但当前项目SVG转换的bbox计算未按图层可见性过滤，仍可能影响缩放基准。预览用于筛查，不替代逐张人工验收。

'''
    body+='\n'.join(f'- [{g}]({url})' for g,url in links)+'\n'
    (ROOT/'reports/验收报告.md').write_text(body,encoding='utf-8')
    readme='''# cad_dataset_v2

本目录是独立版本，保留本批140个DWG、两份旧数据快照、转换结果、原始/标注DXF配对和检查报告。

先读 [验收报告](reports/验收报告.md)，再看 [样本清单](metadata/manifest.csv) 与 [轮廓问题](reports/room_issues.csv)。

未划分训练/验证/测试集；未启动实验；未覆盖旧数据。annotated 与 raw 同坐标，raw 仅移除 GT_* 约定的标注。几何缺陷、标签别名、单位未声明和近重复项均在报告中记录，不以转换成功代替标注质量验收。

可复现脚本执行顺序：CAD2Graph/scripts/dataset/v2/prepare_dataset.py、CAD2Graph/scripts/dataset/v2/audit_dataset.py、CAD2Graph/scripts/dataset/v2/audit_doors.py、CAD2Graph/scripts/dataset/v2/finalize_dataset.py、CAD2Graph/scripts/dataset/v2/verify_delivery.py、CAD2Graph/scripts/dataset/v2/render_report.py。运行环境为 D:/anaconda3/envs/cadchecker/python.exe，工具来源与哈希见 metadata/converter.json。脚本重跑会更新本目录派生文件，不写回来源目录。
'''
    (ROOT/'README.md').write_text(readme,encoding='utf-8')
    # Simple self-contained table with links to local artifacts; no JS/network dependency.
    rows=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['drawing_id'],r['source_person'],r['room_count'],r['invalid_room_count'],r['open_room_count'],', '.join(r['quality_flags'])])+'</tr>' for r in manifest)
    pics=''.join(f'<h2>{html.escape(g)}</h2><a href="{url}"><img src="{url}" loading="lazy" style="width:100%;max-width:1500px"></a>' for g,url in links)
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CAD 数据集 v2 验收</title><style>body{{font:15px system-ui;margin:32px;color:#24313b}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ddd;padding:7px;text-align:left}}th{{background:#eaf2f1;position:sticky;top:0}}p{{line-height:1.7}}a{{color:#08786c}}</style><h1>CAD 数据集 v2 验收</h1><p>140张候选图纸；140对原始/标注文件；未划分数据集。转换成功不代表全部标注合格。</p><p><a href="验收报告.md">完整验收报告</a> · <a href="../metadata/manifest.csv">样本清单CSV</a> · <a href="room_issues.csv">轮廓问题CSV</a> · <a href="duplicates.json">重复检查</a> · <a href="legacy_comparison.json">旧版对照</a></p><p>无效轮廓：{s['invalid_room_polygons']}个，涉及{s['drawings_with_invalid_rooms']}张；未声明单位的图纸须确认绘图单位。表中质量标志是复核清单。</p><table><thead><tr><th>ID</th><th>来源</th><th>房间候选</th><th>无效轮廓</th><th>未闭合标志</th><th>复核项</th></tr></thead><tbody>{rows}</tbody></table>{pics}</html>'''
    (ROOT/'reports/验收预览.html').write_text(page,encoding='utf-8')

if __name__=='__main__':
    manifest=load('metadata/manifest.json');audits=load('reports/dxf_audit.json')
    links=preview(manifest,audits)
    render(manifest,audits,links)
    print('Report and ten contact sheets generated.',flush=True)
