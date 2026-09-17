"""Shared display notices; do not infer program structure from kernel names."""


def pipeline_notice(payload, *, has_placement=None):
    periodic = payload.get('tilesight_periodic') or {}
    loops = periodic.get('loops') or []
    pipeline = periodic.get('source_pipeline')
    if payload.get('status') == 'failed':
        return {'status': 'analysis_failed', 'title': '分析失败，未取得可展示的循环流水',
                'description': '不能据此判断程序没有循环；请查看原始错误。'}
    if not loops and not pipeline:
        return {'status': 'no_periodic_scope', 'title': '当前没有可分析的循环流水',
                'description': '当前结果没有周期流水分析入口，不代表源码没有循环。已有的有限阶段成本、kernel 总时间和诊断仍可查看；未导出阶段起点，不绘制时间线。'}
    if has_placement is False:
        return {'status': 'placement_unavailable', 'title': '循环流水时间线不可用：缺少阶段排程起点',
                'description': '已存在循环分析结构，但当前结果没有可展示的排程；不能解释成没有循环流水。请查看覆盖范围与缺失原因。'}
    return {'status': 'available', 'title': '局部循环流水',
            'description': '展示模型的局部周期排程，不是完整 grid 或实测时间线。'}
