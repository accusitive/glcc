#!/usr/bin/env python3
# Writer of doc/INVENTORY.md, the list of SPIR-V, GLSL.std.450, DXIL, and AIR names Shokado lacks.
# Names are read from the specifications in .spec and from the Metal compiler in .metal. Sections
# without a source are left out.
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLE = re.compile(r'^SKD\(([^)]*)\)')
QUOTED = re.compile(r'"air\.([a-z_0-9.]+)')
DXIL_ROW = re.compile(r'^(\d+) +([A-Z][A-Za-z0-9_]+) +')
DXIL_TABLE = 'ID  Name                                                  Description'
AIR_NAME = re.compile(rb'air\.[a-z_][a-z0-9_.]*')
AIR_RESOURCE = re.compile(r'_(texture|depth)_(1d|2d|3d|cube|buffer_1d)(_ms)?(_array)?$')

INTRODUCTION = (
	'The instructions of SPIR-V, GLSL.std.450, DXIL, and AIR that Shokado lacks, as made by '
	'`tools/inventory.py`. Instructions a generator emits, and the ones whose work Shokado does '
	'with other instructions, are left out. Planned ones belong to the roadmap, TODO.md, or a '
	'design in doc/, and every instruction not sorted otherwise is listed as missing. AIR names '
	'are read from the Metal compiler, which compiles OpenCL C too, and grouped into families with '
	'the texture type left off. Intrinsics, builtins, and metadata keys share one list there and '
	'are told apart by name alone.')

MISSING = 'Missing'
PLANNED = 'Planned'
UNPLANNED = 'Not on the roadmap'
USED = 'Used'
OTHER = 'Out of scope'
ORDER = [MISSING, PLANNED, UNPLANNED, OTHER]

ATOMICS = (PLANNED, 'Atomic types')
BARRIERS = (PLANNED, 'Automatic barriers')
MESH = (PLANNED, 'Task and mesh stages')
RAYS = (PLANNED, 'Ray tracing')
SIMD = (PLANNED, 'Simdgroup operations')
SIZES = (PLANNED, 'Texture sizes, levels, and samples')
AIR_IMAGES = (PLANNED, 'Images in AIR')
DEBUG = (PLANNED, 'Debug info in DEBUG.md')
FEEDBACK = (PLANNED, 'Sampler feedback')
CONTEXTS = (PLANNED, 'Context parameters')
COOPERATIVE = (UNPLANNED, 'Cooperative matrices and vectors')
GRAPHS = (UNPLANNED, 'Work graphs')
TILES = (UNPLANNED, 'Tile shading and imageblocks')
COMMANDS = (UNPLANNED, 'Indirect command buffers')
LEGACY = (OTHER, 'Legacy forms of operations Shokado emits')
VENDOR = (OTHER, 'Vendor extensions')
KERNELS = (OTHER, 'OpenCL kernels')
PROJECTIVE = (OTHER, 'Projective sampling, left out of the language')
POINTERS = (OTHER, 'Pointer results, replaced by the struct results Shokado emits')
METADATA = (OTHER, 'Metadata, types, and attributes')
GEOMETRY = (OTHER, 'Tessellation and geometry stages, not supported')
HALVES = (OTHER, 'Rounding with halves not to even, unlike round in Shokado IR')
FINITE = (USED, '')
TESSELLATION = GEOMETRY
UNKNOWN = (MISSING, 'Intrinsics and builtins')
HAVE = (USED, '')
MULTISAMPLE = (MISSING, 'Multisampling')
LAYERED = (MISSING, 'Layered rendering')
ORDERED = (MISSING, 'Ordered fragment access')
BARYCENTRICS = (MISSING, 'Barycentrics and per-vertex inputs')
STENCIL = (MISSING, 'Stencil export')
DEPTH = (MISSING, 'Conservative depth')
INVARIANT = (MISSING, 'Invariant position')
HELPERS = (MISSING, 'Helper invocations')
COVERAGE = (MISSING, 'Inner coverage')
RATES = (MISSING, 'Variable rate shading')
FETCH = (MISSING, 'Framebuffer fetch')
CLOCK = (MISSING, 'Shader clock')
HINTS = (MISSING, 'Compiler hints')
DEBUGGING = (MISSING, 'Debugging')
DOUBLES = (UNPLANNED, 'Doubles')
OPENCL_C = (OTHER, 'OpenCL C only, not in the Metal shading language')
DISPATCHED = (UNPLANNED, 'Threadgroups sized at dispatch and compute stage_in grids')
SPECIALIZATION = (OTHER, 'Specialization constants, replaced by Shokado instancing')

VENDORS = re.compile(r'(INTEL|ALTERA|NVX?|AMDX?|QCOM|ARM|HUAWEI|GOOGLE)$')

SPIRV_FIRST = [
	(re.compile(r'^Op(DecorationGroup|GroupDecorate|GroupMemberDecorate|CopyObject|ConstantNull'
	            r'|CopyMemory|InBoundsAccessChain|Nop|QuantizeToF16|FOrdNotEqual|FUnord\w+'
	            r'|AtomicI(In|De)crement|Switch|Subgroup\w+KHR|GroupNonUniformQuad(All|Any)KHR'
	            r'|\w*CompositeReplicateEXT|CompositeConstructReplicateEXT|(Spec)?ConstantDataKHR'
	            r'|PoisonKHR|FreezeKHR|Untyped(InBounds)?(Ptr)?AccessChainKHR|InBoundsPtrAccessChain'
	            r'|(Member)?DecorateString|ArithmeticFenceEXT|FmaKHR)$'), HAVE),
	(re.compile(r'^OpSpecConstant'), SPECIALIZATION),
	(re.compile(r'^OpIsHelperInvocationEXT$'), HELPERS),
	(re.compile(r'^Op(Begin|End)InvocationInterlockEXT$'), ORDERED),
	(re.compile(r'^Op(Color|Depth|Stencil)AttachmentReadEXT$'), FETCH),
	(re.compile(r'^OpReadClockKHR$'), CLOCK),
	(re.compile(r'^Op(AssumeTrue|Expect)KHR$'), HINTS),
	(re.compile(r'^OpAbortKHR$'), DEBUGGING),
	(re.compile(r'^OpGroup(IMul|FMul|Bitwise\w+|Logical\w+)KHR$'), KERNELS),
	(re.compile(r'^Op(ConstantSampler|UntypedGroupAsyncCopyKHR|UntypedPrefetchKHR)$'), KERNELS),
	(re.compile(r'^OpExtInstWithForwardRefsKHR$'), DEBUG),
	(re.compile(r'^OpBitcastExtractEXT$'), COOPERATIVE),
]

SPIRV_CAPABILITIES = [
	(re.compile(r'^(RayTracingKHR|RayQueryKHR|RayQueryPositionFetchKHR|RayTracingPositionFetchKHR'
	            r'|RayCullMaskKHR|ShaderInvocationReorderEXT)$'), RAYS),
	(re.compile(r'^MeshShadingEXT$'), MESH),
	(re.compile(r'^(GroupNonUniform\w*|Subgroup(Ballot|Vote)KHR|GroupUniformArithmeticKHR)$'),
	 SIMD),
	(re.compile(r'^(Geometry|GeometryStreams)$'), GEOMETRY),
	(re.compile(r'^Tessellation$'), TESSELLATION),
	(re.compile(r'^(Kernel|Addresses|Pipes|PipeStorage|DeviceEnqueue|Groups|GenericPointer'
	            r'|NamedBarrier|SubgroupDispatch|Linkage)$'), KERNELS),
	(re.compile(r'^(CooperativeMatrix\w*|TensorsARM|GraphARM)$'), COOPERATIVE),
	(re.compile(r'^ImageQuery$'), SIZES),
	(re.compile(r'^AtomicFloat\w*$'), ATOMICS),
	(re.compile(r'^ImageFootprintNV$'), FEEDBACK),
]

SPIRV_NAMES = [
	(re.compile(r'Proj'), PROJECTIVE),
	(re.compile(r'CooperativeMatrix'), COOPERATIVE),
]

SPIRV_CLASSES = {
	'Atomic': ATOMICS, 'Barrier': BARRIERS, 'Pipe': KERNELS, 'Device-Side_Enqueue': KERNELS,
	'Debug': DEBUG
}

STD450_NAMES = [
	(re.compile(r'^(Pack|Unpack)Double2x32$'), DOUBLES),
	(re.compile(r'^InterpolateAt'), MULTISAMPLE),
	(re.compile(r'^(Modf|Frexp)$'), POINTERS),
	(re.compile(r'^Round$'), HALVES),
	(re.compile(r'^(FMin|FMax|FClamp)$'), FINITE),
]

SPIRV_GROUPS = {
	'Reserved': 'Extension instructions', 'Relational_and_Logical': 'Relational and logical',
	'Constant-Creation': 'Constants', 'Type-Declaration': 'Types', 'Control-Flow': 'Control flow'
}

DXIL_NAMES = [
	(re.compile(r'^(QuadVote|VectorReduce(And|Or)|FDot|SampleCmpLevelZero)$'), HAVE),
	(re.compile(r'^PrimitiveID$'), GEOMETRY),
	(re.compile(r'^(Texture2DMSGetSamplePosition|RenderTargetGetSample(Position|Count)'
	            r'|Eval(Snapped|SampleIndex|Centroid)|SampleIndex|Coverage)$'), MULTISAMPLE),
	(re.compile(r'^InnerCoverage$'), COVERAGE),
	(re.compile(r'^IsHelperLane$'), HELPERS),
	(re.compile(r'^(MakeDouble|SplitDouble|Fma_|LegacyDoubleTo\w+)$'), DOUBLES),
	(re.compile(r'^(DebugBreak|IsDebuggingEnabled)$'), DEBUGGING),
	(re.compile(r'_$|^(CreateHandle|CBufferLoad|BufferLoad|BufferStore|BufferUpdateCounter'
	            r'|CreateHandleForLib|Bitcast\w+|LegacyDoubleTo\w+|MinPrecX\w+|TempReg\w+'
	            r'|CycleCounterLegacy)$'), LEGACY),
	(re.compile(r'^(RayQuery_|HitObject_|AllocateRayQuery|TraceRay|ReportHit|CallShader|IgnoreHit'
	            r'|AcceptHitAndEndSearch|HitKind|RayFlags|DispatchRays|WorldRay|ObjectRay'
	            r'|ObjectToWorld|WorldToObject|RayT|InstanceID|InstanceIndex|PrimitiveIndex'
	            r'|GeometryIndex|MaybeReorderThread|ClusterID|TriangleObjectPosition)'), RAYS),
	(re.compile(r'^(SetMeshOutputCounts|EmitIndices|GetMeshPayload|StoreVertexOutput'
	            r'|StorePrimitiveOutput|DispatchMesh)$'), MESH),
	(re.compile(r'^(Wave|Quad|GetGroupWave)'), SIMD),
	(re.compile(r'^Atomic'), ATOMICS),
	(re.compile(r'^Barrier'), BARRIERS),
	(re.compile(r'^(EmitStream|CutStream|EmitThenCutStream|GSInstanceID)$'), GEOMETRY),
	(re.compile(r'^(LoadOutputControlPoint|LoadPatchConstant|DomainLocation|StorePatchConstant'
	            r'|OutputControlPointID)$'), TESSELLATION),
	(re.compile(r'Node|^(AllocateNodeOutputRecords|IncrementOutputCount|OutputComplete'
	            r'|GetInputRecordCount|FinishedCrossGroupSharing|GetRemainingRecursionLevels)$'),
	 GRAPHS),
	(re.compile(r'^LinAlg'), COOPERATIVE),
	(re.compile(r'^WriteSamplerFeedback'), FEEDBACK),
	(re.compile(r'^GetDimensions$'), SIZES),
	(re.compile(r'^ViewID$'), CONTEXTS),
]

AIR_NAMES = [
	(re.compile(r'^(half|native)_|^(acospi|asinpi|atanpi|atan2pi|cbrt|erfc?|expm1|log1p|logb'
	            r'|lgamma(_r)?|tgamma|hypot|remainder|remquo|rootn|pown|mad|is_null|is_uniform'
	            r'|get_private_data|buffer_stride)$'), OPENCL_C),
	(re.compile(r'^(distance|fmod|pow|convert|thread_execution_width|threads_per_threadgroup'
	            r'|threads_per_grid|stage_in|simd_active_threads_mask|simd_shuffle_and_fill_(up|down)'
	            r'|simd_shuffle_rotate_up|(simd|quad)_vote_(all|any)|get_simdgroup_size'
	            r'|get_thread_index_in_(simd|quad)group|get_(simd|quad)group_index_in_threadgroup'
	            r'|get_(simd|quad)groups_per_threadgroup|quadgroup_index_in_threadgroup'
	            r'|quadgroups_per_threadgroup|thread_index_in_quadgroup)$'), HAVE),
	(re.compile(r'^quad_(?!is_helper_thread$)'), HAVE),
	(re.compile(r'^(get_)?dispatch_\w+_per_threadgroup$|stage_in_grid|^set_stage_in_region_compute$'),
	 DISPATCHED),
	(re.compile(r'^(sample_id|sample_mask|sample_mask_in|get_sample_position|centroid'
	            r'|post_depth_coverage|get_color_coverage_mask)$|^interpolate_'), MULTISAMPLE),
	(re.compile(r'^render_target_array_index(_attr)?$'), LAYERED),
	(re.compile(r'^raster_order_group$'), ORDERED),
	(re.compile(r'^(barycentric_coord|vertex_value|get_vertex_value)$'), BARYCENTRICS),
	(re.compile(r'^stencil$'), STENCIL),
	(re.compile(r'^(greater|less)$'), DEPTH),
	(re.compile(r'^invariant$'), INVARIANT),
	(re.compile(r'^(simd|quad)_is_helper_thread$'), HELPERS),
	(re.compile(r'^map_(screen_to_physical|physical_to_screen)_coordinates$'), RATES),
	(re.compile(r'^(point|line|triangle|object|mesh)$'), MESH),
	(re.compile(r'^simdgroup_matrix_'), COOPERATIVE),
	(re.compile(r'_command$'), COMMANDS),
	(re.compile(r'^get_null_wg_event$'), OPENCL_C),
	(re.compile(r'^round$'), HALVES),
	(re.compile(r'^(primitive_id|amplification_id|amplification_count)$'), CONTEXTS),
	(re.compile(r'atomic'), ATOMICS),
	(re.compile(r'barrier'), BARRIERS),
	(re.compile(r'simd|quad'), SIMD),
	(re.compile(r'intersect|acceleration|ray_|curve|visible_function|motion|instance_|primitive_'
	            r'|bounding_box|geometry_id|accept_|continue_search'), RAYS),
	(re.compile(r'mesh|object_|amplification|payload'), MESH),
	(re.compile(r'(^|_)patch(_|$)|control_point'), TESSELLATION),
	(re.compile(r'imageblock|tile'), TILES),
	(re.compile(r'command|pipeline_state|depth_stencil_state'), COMMANDS),
	(re.compile(r'tensor|cooperative'), COOPERATIVE),
	(re.compile(r'^(get_num_mip_levels|get_width|get_height|get_depth|get_array_size'
	            r'|get_num_samples)$'), SIZES),
	(re.compile(r'^(sample|gather|read|write|fence|calculate|get_null|get_read_sampler'
	            r'|get_channel|get_unique_identifier|get_sample_position)'), AIR_IMAGES),
	(re.compile(r'^(vload|vstore|vprintf|os_log|async_wg|wait_wg|get_global|get_local'
	            r'|get_group_id|get_num_groups|shuffle|rounding_mode|vec_type_hint'
	            r'|work_group_size|max_work_group_size|wg$|get_work_dim)'), KERNELS),
	(re.compile(r'^(instancing|multi_level_instancing|triangle_data|world_space|extended_limits'
	            r'|opaque_primitive|key_frame_count|max_distance|min_distance|origin$'
	            r'|direction$)'), RAYS),
	(re.compile(r'(_type|_attr)$|^(ci|stitching|dyld|arg|record|user|tls|module|linked'
	            r'|inline_type_info|function_(constant|constants|group|groups|id|type|handle)'
	            r'|fc_initializer|external|emulat|global_binding|bitcode|workaround'
	            r'|supports_family|source_file_name|signature|rename_qualified|visible|location'
	            r'|request|lvalue|rvalue|normalize_function|is_function_constant_defined'
	            r'|static_init|indirect|interpolation_function|is_equal_function|is_null_function'
	            r'|disabled|constant$|shared$|texture$|load$|store$|struct_type_info)'), METADATA),
]


def rows(name):
	out = []
	for line in (ROOT / 'src/lib/shokado/tab' / name).read_text().split('\n'):
		match = TABLE.match(line)
		if match:
			out.append([field.strip() for field in match.group(1).split(',')])
	return out


def classify(rules, text, fallback):
	for pattern, status in rules:
		if pattern.search(text):
			return status
	return fallback


def spec(path):
	path = ROOT / '.spec' / path
	return path.read_text() if path.exists() else None


def spirv():
	text = spec('spirv/spirv.core.grammar.json')
	if not text:
		return None, []
	grammar = json.loads(text)
	used = {int(row[1]) for row in rows('spirv_op.inl')}
	out = []
	for inst in grammar['instructions']:
		marks = inst.get('capabilities', []) + inst.get('extensions', [])
		group = SPIRV_GROUPS.get(inst['class'], inst['class'].replace('_', ' ').replace('-', ' '))
		status = (USED, '') if inst['opcode'] in used else None
		status = status or classify(SPIRV_FIRST, inst['opname'], None)
		for mark in marks:
			status = status or classify(SPIRV_CAPABILITIES, mark, None)
		if not status and any(VENDORS.search(mark) for mark in marks):
			status = VENDOR
		status = status or classify(SPIRV_NAMES, inst['opname'], None)
		status = status or SPIRV_CLASSES.get(inst['class'], (MISSING, group))
		out.append((inst['opname'], inst['opcode'], status))
	version = (grammar['major_version'], grammar['minor_version'], grammar['revision'])
	return 'SPIR-V %d.%d revision %d' % version, out


def std450():
	text = spec('spirv/extinst.glsl.std.450.grammar.json')
	if not text:
		return None, []
	grammar = json.loads(text)
	opcodes = rows('ir_opcode.inl')
	used = {int(row[15]) for row in opcodes if row[15] != '0' and row[21] == 'NONE'}
	out = []
	for inst in grammar['instructions']:
		status = (USED, '') if inst['opcode'] in used else None
		status = status or classify(STD450_NAMES, inst['opname'], (MISSING, 'Extended instructions'))
		out.append((inst['opname'], inst['opcode'], status))
	return 'GLSL.std.450', out


def dxil():
	text = spec('direct3d/DXIL.rst')
	if not text:
		return None, []
	used = {int(row[1]) for row in rows('dxil_op.inl')}
	table = text[text.index(DXIL_TABLE):].split('\n\n')[0]
	out = []
	for line in table.split('\n'):
		match = DXIL_ROW.match(line)
		if not match or match.group(2).startswith('Reserved'):
			continue
		number, name = int(match.group(1)), match.group(2)
		status = (USED, '') if number in used else None
		out.append((name, number, status or classify(DXIL_NAMES, name, (MISSING, 'Operations'))))
	return 'DXIL.rst', out


def air():
	compilers = sorted(ROOT.glob('.metal/metal/*/bin/metal.exe'))
	if not compilers:
		return None, []
	names = set()
	for match in AIR_NAME.finditer(compilers[-1].read_bytes()):
		base = match.group().decode()[4:].split('.')[0]
		names.add(AIR_RESOURCE.sub('', base.removeprefix('fast_')))
	used = set()
	for row in rows('air_op.inl'):
		used |= {field.strip('"').split('.')[0].removeprefix('fast_') for field in row[1:3]}
	tables = sorted((ROOT / 'src/lib/shokado/tab').glob('*.inl'))
	sources = [ROOT / 'src/lib/shokado/skd_gen_air.c'] + tables
	for source in sources:
		found = QUOTED.findall(source.read_text())
		used |= {AIR_RESOURCE.sub('', name.split('.')[0]) for name in found}
	out = []
	for name in sorted(names - {''}):
		status = (USED, '') if name in used else classify(AIR_NAMES, name, UNKNOWN)
		out.append((name, None, status))
	return 'the Metal compiler ' + compilers[-1].parent.parent.name, out


def section(title, source, entries):
	counts = {}
	for _, _, (status, _) in entries:
		counts[status] = counts.get(status, 0) + 1
	missing = [entry for entry in entries if entry[2][0] != USED]
	lines = ['## ' + title, '', '%d names from %s that Shokado lacks.' % (len(missing), source), '']
	lines += ['| Status | Count |', '| --- | --- |']
	lines += ['| %s | %d |' % (status, counts[status]) for status in ORDER if status in counts]
	for status in ORDER:
		groups = {}
		for name, number, (kind, group) in entries:
			if kind == status:
				text = '`%s`' % name if number is None else '`%s` %d' % (name, number)
				groups.setdefault(group or title, []).append(text)
		if groups:
			lines += ['', '### ' + status, '', '| Group | Instructions |', '| --- | --- |']
			lines += ['| %s | %s |' % (group, ', '.join(groups[group])) for group in sorted(groups)]
	return lines + ['']


def main(args):
	target = Path(args[0]) if args else ROOT / 'doc/INVENTORY.md'
	lines = ['# Inventory', '', INTRODUCTION, '']
	sections = (('SPIR-V', spirv()), ('GLSL.std.450', std450()), ('DXIL', dxil()), ('AIR', air()))
	for title, (source, entries) in sections:
		if entries:
			lines += section(title, source, entries)
	target.write_text('\n'.join(lines))
	return 0


if __name__ == '__main__':
	sys.exit(main(sys.argv[1:]))
