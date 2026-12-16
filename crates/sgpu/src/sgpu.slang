/// NOTE: Slang support for sgpu is not done currently. it is under progress.

module sgpu;

#define DECL_IMAGES(T, SUFFIX)                                                 \
  [[vk::binding(0, 0)]]                                                        \
  Texture1D<T> _s1d_##SUFFIX[];                                                \
  [[vk::binding(0, 0)]]                                                        \
  Texture2D<T> _s2d_##SUFFIX[];                                                \
  [[vk::binding(0, 0)]]                                                        \
  Texture3D<T> _s3d_##SUFFIX[];                                                \
  [[vk::binding(0, 0)]]                                                        \
  TextureCube<T> _scube_##SUFFIX[];                                            \
  [[vk::binding(1, 0)]]                                                        \
  RWTexture1D<T> _rw1d_##SUFFIX[];                                             \
  [[vk::binding(1, 0)]]                                                        \
  RWTexture2D<T> _rw2d_##SUFFIX[];                                             \
  [[vk::binding(1, 0)]]                                                        \
  RWTexture3D<T> _rw3d_##SUFFIX[];                                             \
                                                                               \
  public Texture1D<T> get_sampled_1d_##SUFFIX(uint h) {                        \
    return _s1d_##SUFFIX[NonUniformResourceIndex(h)];                          \
  }                                                                            \
  public Texture2D<T> get_sampled_2d_##SUFFIX(uint h) {                        \
    return _s2d_##SUFFIX[NonUniformResourceIndex(h)];                          \
  }                                                                            \
  public Texture3D<T> get_sampled_3d_##SUFFIX(uint h) {                        \
    return _s3d_##SUFFIX[NonUniformResourceIndex(h)];                          \
  }                                                                            \
  public TextureCube<T> get_sampled_cube_##SUFFIX(uint h) {                    \
    return _scube_##SUFFIX[NonUniformResourceIndex(h)];                        \
  }                                                                            \
  public RWTexture1D<T> get_rw_1d_##SUFFIX(uint h) {                           \
    return _rw1d_##SUFFIX[NonUniformResourceIndex(h)];                         \
  }                                                                            \
  public RWTexture2D<T> get_rw_2d_##SUFFIX(uint h) {                           \
    return _rw2d_##SUFFIX[NonUniformResourceIndex(h)];                         \
  }                                                                            \
  public RWTexture3D<T> get_rw_3d_##SUFFIX(uint h) {                           \
    return _rw3d_##SUFFIX[NonUniformResourceIndex(h)];                         \
  }

DECL_IMAGES(float, f)
DECL_IMAGES(float2, f2)
DECL_IMAGES(float3, f3)
DECL_IMAGES(float4, f4)
DECL_IMAGES(half, h)
DECL_IMAGES(half2, h2)
DECL_IMAGES(half3, h3)
DECL_IMAGES(half4, h4)
DECL_IMAGES(uint, u)
DECL_IMAGES(uint2, u2)
DECL_IMAGES(uint3, u3)
DECL_IMAGES(uint4, u4)
DECL_IMAGES(int, i)
DECL_IMAGES(int2, i2)
DECL_IMAGES(int3, i3)
DECL_IMAGES(int4, i4)

#undef DECL_IMAGES

// Buffers :

[[vk::binding(2, 0)]]
ByteAddressBuffer _buffers[];

[[vk::binding(2, 0)]]
RWByteAddressBuffer _rw_buffers[];

public struct ReadOnlyBuffer<T> {
  uint handle;

  public T load(uint byte_offset = 0) {
    return _buffers[NonUniformResourceIndex(handle)].Load<T>(byte_offset);
  }

  public T load_indexed(uint index) {
    return _buffers[NonUniformResourceIndex(handle)].Load<T>(index * sizeof(T));
  }

  public __subscript(uint index)->T {
    get { return load_indexed(index); }
  // set {}
  }
};

public struct ReadWriteBuffer<T> {
  uint handle;

  public T load(uint byte_offset = 0) {
    return _rw_buffers[NonUniformResourceIndex(handle)].Load<T>(byte_offset);
  }

  public T load_indexed(uint index) {
    return _rw_buffers[NonUniformResourceIndex(handle)].Load<T>(index *
                                                                sizeof(T));
  }

  public void store(T value, uint byte_offset = 0) {
    _rw_buffers[NonUniformResourceIndex(handle)].Store<T>(byte_offset, value);
  }

  public void store_indexed(T value, uint index) {
    _rw_buffers[NonUniformResourceIndex(handle)].Store<T>(index * sizeof(T),
                                                          value);
  }

  public __subscript(uint index)->T {
    get { return load_indexed(index); }
  // an issue?
    set { store_indexed(newValue, index); }
  }

  public uint interlocked_add(uint byte_offset, uint value) {
    uint old;
    _rw_buffers[NonUniformResourceIndex(handle)].InterlockedAdd(byte_offset,
                                                                value, old);
    return old;
  }

  public uint interlocked_min(uint byte_offset, uint value) {
    uint old;
    _rw_buffers[NonUniformResourceIndex(handle)].InterlockedMin(byte_offset,
                                                                value, old);
    return old;
  }

  public uint interlocked_max(uint byte_offset, uint value) {
    uint old;
    _rw_buffers[NonUniformResourceIndex(handle)].InterlockedMax(byte_offset,
                                                                value, old);
    return old;
  }

  public uint interlocked_compare_exchange(uint byte_offset, uint compare,
                                           uint value) {
    uint old;
    _rw_buffers[NonUniformResourceIndex(handle)].InterlockedCompareExchange(
        byte_offset, compare, value, old);
    return old;
  }
};

public ReadOnlyBuffer<T> get_buffer<T>(uint handle) {
  ReadOnlyBuffer<T> buf;
  buf.handle = handle;
  return buf;
}

public ReadWriteBuffer<T> get_rw_buffer<T>(uint handle) {
  ReadWriteBuffer<T> buf;
  buf.handle = handle;
  return buf;
}

// Samplers :

[[vk::binding(3, 0)]]
SamplerState _samplers[];

public SamplerState get_sampler(uint handle) {
  return _samplers[NonUniformResourceIndex(handle)];
}

// Acceleration structures (VK_KHR_ray_query) :

[[vk::binding(4, 0)]]
RaytracingAccelerationStructure _tlases[];

// The bindless route: `handle` is `Tlas::descriptor_index` on the host side.
public RaytracingAccelerationStructure get_tlas(uint handle) {
  return _tlases[NonUniformResourceIndex(handle)];
}

// Ray query (VK_KHR_ray_query) :
//
// Mirrors the `sgpu_shaders` ray query ABI: `RayQueryHit`, the
// `RayQueryTraversal` wrapper and the `ray_closest` / `ray_any` /
// `ray_visibility` complete traversals. `ray_flags` is a combination of the
// `RAY_FLAG_*` constants.

public struct RayQueryHit {
  // Distance along the ray of the hit
  public float t;
  // Barycentric coordinates of the hit inside the triangle
  public float2 barycentrics;
  // The 24 bit `BlasInstance::custom_index` of the hit instance
  public uint instance_custom_index;
  // Index of the hit instance inside the TLAS
  public uint instance_id;
  // Index of the geometry inside the hit BLAS
  public uint geometry_index;
  // Index of the primitive (triangle) inside that geometry
  public uint primitive_index;
  // `true` when the ray hit the front face of the triangle
  public bool front_face;
};

// A ray query initialized for one ray, ready to traverse. The query is the
// storage of this struct, so create the traversal on the stack of the
// function that consumes it.
public struct RayQueryTraversal {
  RayQuery<RAY_FLAG_NONE> query;

  // Initializes the query for the ray `origin + t * direction` over
  // `[tmin, tmax]` against `tlas`; nothing is traversed yet.
  [mutating]
  public void init(RaytracingAccelerationStructure tlas, uint ray_flags,
                   uint cull_mask, float3 origin, float tmin, float3 direction,
                   float tmax) {
    query.TraceRayInline(tlas, RAY_FLAG(ray_flags), cull_mask,
                         RayDesc(origin, tmin, direction, tmax));
  }

  // True while traversal is incomplete; the caller then decides what to do
  // with `candidate()`. Opaque hits are committed by the fixed function and
  // never suspend this.
  [mutating]
  public bool proceed() { return query.Proceed(); }

  // The candidate intersection waiting for a decision.
  [mutating]
  public CANDIDATE_TYPE candidate() { return query.CandidateType(); }

  // Commits the current candidate so it can become the closest hit. Only
  // valid for `CANDIDATE_NON_OPAQUE_TRIANGLE` candidates.
  [mutating]
  public void confirm() { query.CommitNonOpaqueTriangleHit(); }

  // Stops the traversal; hits committed so far stay readable.
  [mutating]
  public void terminate() { query.Abort(); }

  // The committed hit, or none when nothing was hit.
  [mutating]
  public Optional<RayQueryHit> closest_hit() {
    if (query.CommittedStatus() == COMMITTED_NOTHING) {
      return Optional<RayQueryHit>();
    }
    RayQueryHit hit;
    hit.t = query.CommittedRayT();
    hit.barycentrics = query.CommittedRayBarycentrics();
    hit.instance_custom_index = uint(query.CommittedRayInstanceCustomIndex());
    hit.instance_id = uint(query.CommittedRayInstanceId());
    hit.geometry_index = uint(query.CommittedRayGeometryIndex());
    hit.primitive_index = uint(query.CommittedRayPrimitiveIndex());
    hit.front_face = query.CommittedRayFrontFace();
    return Optional<RayQueryHit>(hit);
  }

  // The candidate currently under consideration as a hit. Only valid for
  // triangle candidates and only between `proceed()` and a decision.
  [mutating]
  public RayQueryHit candidate_hit() {
    RayQueryHit hit;
    hit.t = query.CandidateTriangleRayT();
    hit.barycentrics = query.CandidateRayBarycentrics();
    hit.instance_custom_index = uint(query.CandidateRayInstanceCustomIndex());
    hit.instance_id = uint(query.CandidateRayInstanceId());
    hit.geometry_index = uint(query.CandidateRayGeometryIndex());
    hit.primitive_index = uint(query.CandidateRayPrimitiveIndex());
    hit.front_face = query.CandidateRayFrontFace();
    return hit;
  }
};

// Traces against `tlas` and returns the closest hit, or none. Every triangle
// candidate is confirmed, so `t` is the nearest intersection; AABB candidates
// are skipped (they need an intersection shader).
public Optional<RayQueryHit> ray_closest(RaytracingAccelerationStructure tlas,
                                         uint ray_flags, uint cull_mask,
                                         float3 origin, float tmin,
                                         float3 direction, float tmax) {
  RayQueryTraversal q;
  q.init(tlas, ray_flags, cull_mask, origin, tmin, direction, tmax);
  while (q.proceed()) {
    if (q.candidate() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
      q.confirm();
    }
  }
  return q.closest_hit();
}

// Traces against `tlas` and returns an intersection — the first one the
// shader is asked about, or, when every hit is opaque and none of them ever
// suspends `proceed`, the closest one. None when the ray hits nothing. AABB
// candidates are skipped (they need an intersection shader).
public Optional<RayQueryHit> ray_any(RaytracingAccelerationStructure tlas,
                                     uint ray_flags, uint cull_mask,
                                     float3 origin, float tmin,
                                     float3 direction, float tmax) {
  RayQueryTraversal q;
  q.init(tlas, ray_flags, cull_mask, origin, tmin, direction, tmax);
  while (q.proceed()) {
    if (q.candidate() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
      q.confirm();
      return q.closest_hit();
    }
  }
  // Opaque hits are committed by the fixed function without ever suspending
  // `proceed`, so a ray that only hit opaque geometry ends the loop with a
  // committed hit the shader was never asked about.
  return q.closest_hit();
}

// Visibility (shadow) test: `true` when the ray reaches `tmax` without
// hitting anything, `false` when something blocks it.
public bool ray_visibility(RaytracingAccelerationStructure tlas, uint ray_flags,
                           uint cull_mask, float3 origin, float tmin,
                           float3 direction, float tmax) {
  RayQueryTraversal q;
  q.init(tlas, ray_flags, cull_mask, origin, tmin, direction, tmax);
  while (q.proceed()) {
    if (q.candidate() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
      q.confirm();
      q.terminate();
      return false;
    }
  }
  // As in `ray_any`: an opaque hit never suspends `proceed`, so the absence
  // of a committed hit is what actually means "visible".
  return !q.closest_hit().hasValue;
}
