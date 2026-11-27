import * as THREE from 'three';
import {
  createSeededRng,
  hashSeed,
  resolveBallisticImpulse,
} from './impactSystem';
import {
  getActiveWorldMaxBound,
  getGroundSurfaceY,
  resolveRagdollObstacleBounce,
} from './physics';
import { R16Rig } from './r16Character';

const GRAVITY = -28.0;
const SUBSTEPS = 5;
const CONSTRAINT_ITERS = 4;

// Node indices in the articulated 17-particle skeleton
export const RAGDOLL_NODE = {
  PELVIS: 0,
  HIP_L: 1,
  HIP_R: 2,
  PELVIS_FWD: 3,
  CHEST_BASE: 4,
  SHOULDER_L: 5,
  SHOULDER_R: 6,
  CHEST_FWD: 7,
  HEAD: 8,
  ELBOW_L: 9,
  HAND_L: 10,
  ELBOW_R: 11,
  HAND_R: 12,
  KNEE_L: 13,
  FOOT_L: 14,
  KNEE_R: 15,
  FOOT_R: 16,
} as const;

const NODE_COUNT = 17;

interface DistEdge {
  a: number;
  b: number;
  rest: number;
  stiffness: number;
}

const IDENTITY_QUAT = new THREE.Quaternion();

const BONE_COUNT = 15; // bodyPivot, pelvis, waist, chest, head, left/right UpperArm, LowerArm, Hand, UpperLeg, LowerLeg, Foot

export class R16Ragdoll {
  private readonly rig: R16Rig;
  public active = false;

  // Articulated simulation arrays (zero per-frame heap allocations)
  private readonly px = new Float64Array(NODE_COUNT);
  private readonly py = new Float64Array(NODE_COUNT);
  private readonly pz = new Float64Array(NODE_COUNT);
  private readonly ox = new Float64Array(NODE_COUNT);
  private readonly oy = new Float64Array(NODE_COUNT);
  private readonly oz = new Float64Array(NODE_COUNT);
  private readonly vx = new Float64Array(NODE_COUNT);
  private readonly vy = new Float64Array(NODE_COUNT);
  private readonly vz = new Float64Array(NODE_COUNT);
  private readonly invMass = new Float64Array(NODE_COUNT);
  private readonly radius = new Float64Array(NODE_COUNT);
  private readonly restitution = new Float64Array(NODE_COUNT);
  private readonly nodeGrounded = new Uint8Array(NODE_COUNT);

  private readonly rigHipX: number;
  private readonly rigShoulderX: number;
  private readonly edges: DistEdge[] = [];

  private readonly pelvisWorldPos = new THREE.Vector3();
  private readonly pelvisVel = new THREE.Vector3();
  private readonly feetRefPos = new THREE.Vector3();

  private elapsedTime = 0;
  private settleTime = 0;
  private groundedContact = false;
  private settled = false;
  private bounceCount = 0;
  private pendingImpactSpeed = 0;
  private readonly pendingImpactPos = new THREE.Vector3();
  private readonly _impactOut = { pos: new THREE.Vector3(), speed: 0 };
  private rngState = 0x6d2b79f5;

  // Recovery pose snapshot for smooth ragdoll -> animator blend
  private hasRecoverySnapshot = false;
  private readonly recPelvisPos = new THREE.Vector3();
  private readonly recRootPos = new THREE.Vector3();
  private readonly recQuats: THREE.Quaternion[] = Array.from(
    { length: BONE_COUNT },
    () => new THREE.Quaternion(),
  );

  // Reusable math scratch objects (zero GC)
  private readonly _vRight = new THREE.Vector3();
  private readonly _vUp = new THREE.Vector3();
  private readonly _vBack = new THREE.Vector3();
  private readonly _vFwd = new THREE.Vector3();
  private readonly _cRight = new THREE.Vector3();
  private readonly _cUp = new THREE.Vector3();
  private readonly _cBack = new THREE.Vector3();
  private readonly _vA = new THREE.Vector3();
  private readonly _vB = new THREE.Vector3();
  private readonly _vC = new THREE.Vector3();
  private readonly _mat = new THREE.Matrix4();
  private readonly _qPelvisWorld = new THREE.Quaternion();
  private readonly _qPelvisInv = new THREE.Quaternion();
  private readonly _qChestWorld = new THREE.Quaternion();
  private readonly _qChestInv = new THREE.Quaternion();
  private readonly _qSpine = new THREE.Quaternion();
  private readonly _qHeadWorld = new THREE.Quaternion();
  private readonly _qBoneLocal = new THREE.Quaternion();
  private readonly _qParentWorld = new THREE.Quaternion();
  private readonly _qParentInv = new THREE.Quaternion();
  private readonly _qUpperWorld = new THREE.Quaternion();
  private readonly _qBlendTmp = new THREE.Quaternion();
  private readonly _scratchPos = { x: 0, y: 0, z: 0 };
  private readonly _scratchVel = { x: 0, y: 0, z: 0 };

  constructor(rig: R16Rig) {
    this.rig = rig;
    this.rigHipX = Math.max(0.11, Math.abs(rig.leftUpperLeg.position.x) || 0.145);
    this.rigShoulderX = Math.max(0.28, Math.abs(rig.leftUpperArm.position.x) || 0.38);

    this.initNodeProperties();
    this.buildSkeletonEdges();
  }

  private initNodeProperties(): void {
    const N = RAGDOLL_NODE;
    const masses = [
      3.2, // PELVIS
      1.4, // HIP_L
      1.4, // HIP_R
      1.2, // PELVIS_FWD
      3.0, // CHEST_BASE
      1.45, // SHOULDER_L
      1.45, // SHOULDER_R
      1.3, // CHEST_FWD
      1.9, // HEAD
      0.75, // ELBOW_L
      0.55, // HAND_L
      0.75, // ELBOW_R
      0.55, // HAND_R
      1.1, // KNEE_L
      0.85, // FOOT_L
      1.1, // KNEE_R
      0.85, // FOOT_R
    ];
    const radii = [
      0.175, // PELVIS
      0.13, // HIP_L
      0.13, // HIP_R
      0.145, // PELVIS_FWD
      0.18, // CHEST_BASE
      0.13, // SHOULDER_L
      0.13, // SHOULDER_R
      0.15, // CHEST_FWD
      0.24, // HEAD
      0.105, // ELBOW_L
      0.10, // HAND_L
      0.105, // ELBOW_R
      0.10, // HAND_R
      0.125, // KNEE_L
      0.12, // FOOT_L
      0.125, // KNEE_R
      0.12, // FOOT_R
    ];
    const bounces = [
      0.24, 0.2, 0.2, 0.18, 0.22, 0.18, 0.18, 0.18, 0.2, 0.12, 0.1, 0.12, 0.1,
      0.14, 0.12, 0.14, 0.12,
    ];
    for (let i = 0; i < NODE_COUNT; i++) {
      this.invMass[i] = 1 / masses[i];
      this.radius[i] = radii[i];
      this.restitution[i] = bounces[i];
    }
    void N;
  }

  private setStandingNodesRelative(
    rx: Float64Array,
    ry: Float64Array,
    rz: Float64Array,
  ): void {
    const N = RAGDOLL_NODE;
    const h = this.rigHipX;
    const s = this.rigShoulderX;

    rx[N.PELVIS] = 0;
    ry[N.PELVIS] = 0.88;
    rz[N.PELVIS] = 0;
    rx[N.HIP_L] = -h;
    ry[N.HIP_L] = 0.86;
    rz[N.HIP_L] = 0;
    rx[N.HIP_R] = h;
    ry[N.HIP_R] = 0.86;
    rz[N.HIP_R] = 0;
    rx[N.PELVIS_FWD] = 0;
    ry[N.PELVIS_FWD] = 0.96;
    rz[N.PELVIS_FWD] = -0.17;

    rx[N.CHEST_BASE] = 0;
    ry[N.CHEST_BASE] = 1.07;
    rz[N.CHEST_BASE] = 0;
    rx[N.SHOULDER_L] = -s;
    ry[N.SHOULDER_L] = 1.42;
    rz[N.SHOULDER_L] = 0;
    rx[N.SHOULDER_R] = s;
    ry[N.SHOULDER_R] = 1.42;
    rz[N.SHOULDER_R] = 0;
    rx[N.CHEST_FWD] = 0;
    ry[N.CHEST_FWD] = 1.26;
    rz[N.CHEST_FWD] = -0.18;

    rx[N.HEAD] = 0;
    ry[N.HEAD] = 1.77;
    rz[N.HEAD] = 0;

    rx[N.ELBOW_L] = -s;
    ry[N.ELBOW_L] = 1.18;
    rz[N.ELBOW_L] = 0;
    rx[N.HAND_L] = -s;
    ry[N.HAND_L] = 0.84;
    rz[N.HAND_L] = 0;

    rx[N.ELBOW_R] = s;
    ry[N.ELBOW_R] = 1.18;
    rz[N.ELBOW_R] = 0;
    rx[N.HAND_R] = s;
    ry[N.HAND_R] = 0.84;
    rz[N.HAND_R] = 0;

    rx[N.KNEE_L] = -h;
    ry[N.KNEE_L] = 0.50;
    rz[N.KNEE_L] = 0;
    rx[N.FOOT_L] = -h;
    ry[N.FOOT_L] = 0.09;
    rz[N.FOOT_L] = 0;

    rx[N.KNEE_R] = h;
    ry[N.KNEE_R] = 0.50;
    rz[N.KNEE_R] = 0;
    rx[N.FOOT_R] = h;
    ry[N.FOOT_R] = 0.09;
    rz[N.FOOT_R] = 0;
  }

  private buildSkeletonEdges(): void {
    const rx = new Float64Array(NODE_COUNT);
    const ry = new Float64Array(NODE_COUNT);
    const rz = new Float64Array(NODE_COUNT);
    this.setStandingNodesRelative(rx, ry, rz);

    const addEdge = (a: number, b: number, stiffness = 1.0) => {
      const rest = Math.hypot(rx[a] - rx[b], ry[a] - ry[b], rz[a] - rz[b]);
      this.edges.push({ a, b, rest, stiffness });
    };

    const N = RAGDOLL_NODE;
    // Rigid Pelvis tetrahedron
    addEdge(N.PELVIS, N.HIP_L, 1.0);
    addEdge(N.PELVIS, N.HIP_R, 1.0);
    addEdge(N.PELVIS, N.PELVIS_FWD, 1.0);
    addEdge(N.HIP_L, N.HIP_R, 1.0);
    addEdge(N.HIP_L, N.PELVIS_FWD, 1.0);
    addEdge(N.HIP_R, N.PELVIS_FWD, 1.0);

    // Rigid Chest tetrahedron
    addEdge(N.CHEST_BASE, N.SHOULDER_L, 1.0);
    addEdge(N.CHEST_BASE, N.SHOULDER_R, 1.0);
    addEdge(N.CHEST_BASE, N.CHEST_FWD, 1.0);
    addEdge(N.SHOULDER_L, N.SHOULDER_R, 1.0);
    addEdge(N.SHOULDER_L, N.CHEST_FWD, 1.0);
    addEdge(N.SHOULDER_R, N.CHEST_FWD, 1.0);

    // Articulated Spine
    addEdge(N.PELVIS, N.CHEST_BASE, 1.0);

    // Arms
    addEdge(N.SHOULDER_L, N.ELBOW_L, 1.0);
    addEdge(N.ELBOW_L, N.HAND_L, 1.0);
    addEdge(N.SHOULDER_R, N.ELBOW_R, 1.0);
    addEdge(N.ELBOW_R, N.HAND_R, 1.0);

    // Legs
    addEdge(N.HIP_L, N.KNEE_L, 1.0);
    addEdge(N.KNEE_L, N.FOOT_L, 1.0);
    addEdge(N.HIP_R, N.KNEE_R, 1.0);
    addEdge(N.KNEE_R, N.FOOT_R, 1.0);
  }

  public getVelocity(): THREE.Vector3 {
    return this.pelvisVel;
  }

  public getPosition(): THREE.Vector3 {
    return this.pelvisWorldPos;
  }

  public getFeetWorldPosition(out = this.feetRefPos): THREE.Vector3 {
    const px = this.pelvisWorldPos.x;
    const pz = this.pelvisWorldPos.z;
    const surfY = getGroundSurfaceY(px, pz, this.pelvisWorldPos.y + 0.6);
    const minY = Math.min(
      this.py[RAGDOLL_NODE.PELVIS] - 0.52,
      this.py[RAGDOLL_NODE.FOOT_L] - 0.09,
      this.py[RAGDOLL_NODE.FOOT_R] - 0.09,
    );
    out.set(px, Math.max(surfY, minY), pz);
    return out;
  }

  public isGroundedOrSettled(): boolean {
    return this.settled || (this.groundedContact && Math.abs(this.pelvisVel.y) < 1.8);
  }

  public getParticlePosition(index: number, out = new THREE.Vector3()): THREE.Vector3 {
    const i = Math.max(0, Math.min(NODE_COUNT - 1, index));
    out.set(this.px[i], this.py[i], this.pz[i]);
    return out;
  }

  public getMaxEdgeStretchError(): number {
    let maxErr = 0;
    for (let i = 0; i < this.edges.length; i++) {
      const e = this.edges[i];
      const d = Math.hypot(
        this.px[e.a] - this.px[e.b],
        this.py[e.a] - this.py[e.b],
        this.pz[e.a] - this.pz[e.b],
      );
      const err = Math.abs(d - e.rest);
      if (err > maxErr) maxErr = err;
    }
    return maxErr;
  }

  public consumeSurfaceImpact(): { pos: THREE.Vector3; speed: number } | null {
    if (this.pendingImpactSpeed < 3.0) return null;
    this._impactOut.pos.copy(this.pendingImpactPos);
    this._impactOut.speed = this.pendingImpactSpeed;
    this.pendingImpactSpeed = 0;
    return this._impactOut;
  }

  /**
   * Shifts all articulated ragdoll particles rigidly by a smoothed delta toward
   * authoritative network state, preventing joint stretching and respecting a post-launch grace window.
   */
  public reconcilePosition(
    targetRootPos: THREE.Vector3,
    rate = 10.5,
    dt = 0.016,
    minDriftMeters = 0.55,
  ): void {
    if (!this.active) return;

    const targetPelvisX = targetRootPos.x;
    const targetPelvisZ = targetRootPos.z;
    const groundY = getGroundSurfaceY(targetPelvisX, targetPelvisZ, targetRootPos.y + 0.6);
    const currentOffsetAboveGround = Math.max(
      0.19,
      this.pelvisWorldPos.y - getGroundSurfaceY(this.pelvisWorldPos.x, this.pelvisWorldPos.z, this.pelvisWorldPos.y + 0.6),
    );
    const targetPelvisY = Math.max(
      groundY + 0.19,
      targetRootPos.y + Math.min(0.88, currentOffsetAboveGround),
    );

    const errX = targetPelvisX - this.pelvisWorldPos.x;
    const errY = targetPelvisY - this.pelvisWorldPos.y;
    const errZ = targetPelvisZ - this.pelvisWorldPos.z;
    const errMag = Math.hypot(errX, errY, errZ);
    if (errMag < minDriftMeters) return;

    const excessRatio = (errMag - minDriftMeters) / errMag;
    const alpha = (1 - Math.exp(-rate * Math.min(dt, 0.05))) * excessRatio;
    const dx = errX * alpha;
    const dy = errY * alpha;
    const dz = errZ * alpha;

    for (let i = 0; i < NODE_COUNT; i++) {
      this.px[i] += dx;
      this.py[i] += dy;
      this.pz[i] += dz;
    }
    this.pelvisWorldPos.set(
      this.px[RAGDOLL_NODE.PELVIS],
      this.py[RAGDOLL_NODE.PELVIS],
      this.pz[RAGDOLL_NODE.PELVIS],
    );
  }

  public trigger(
    startPos: THREE.Vector3,
    initialVel: THREE.Vector3,
    facingYaw: number,
    knockbackImpulse?: THREE.Vector3,
    seed?: number,
  ): void {
    const resolvedSeed =
      typeof seed === 'number' && Number.isFinite(seed) && seed !== 0
        ? seed >>> 0
        : hashSeed(
            `${Math.round(startPos.x * 100)}:${Math.round(startPos.y * 100)}:${Math.round(startPos.z * 100)}:${Math.round(facingYaw * 100)}:${Math.round((knockbackImpulse?.x ?? 0) * 100)}`,
          );
    this.rngState = resolvedSeed;
    const rng = createSeededRng(resolvedSeed);

    this.active = true;
    this.elapsedTime = 0;
    this.settleTime = 0;
    this.settled = false;
    this.groundedContact = false;
    this.bounceCount = 0;
    this.pendingImpactSpeed = 0;
    this.nodeGrounded.fill(0);

    // Initialize particles from exact standing skeleton rotated by facingYaw at startPos
    const relX = new Float64Array(NODE_COUNT);
    const relY = new Float64Array(NODE_COUNT);
    const relZ = new Float64Array(NODE_COUNT);
    this.setStandingNodesRelative(relX, relY, relZ);

    const sinY = Math.sin(facingYaw);
    const cosY = Math.cos(facingYaw);
    for (let i = 0; i < NODE_COUNT; i++) {
      const lx = relX[i];
      const ly = relY[i];
      const lz = relZ[i];
      // Three.js Y-rotation matrix: x' = x*cos + z*sin, z' = -x*sin + z*cos
      this.px[i] = startPos.x + lx * cosY + lz * sinY;
      this.py[i] = startPos.y + ly;
      this.pz[i] = startPos.z - lx * sinY + lz * cosY;
    }

    // Clamp baseline so feet/body don't start underground
    const groundY = getGroundSurfaceY(startPos.x, startPos.z, startPos.y + 0.6);
    const minInitY = this.py[RAGDOLL_NODE.FOOT_L] - this.radius[RAGDOLL_NODE.FOOT_L];
    if (minInitY < groundY) {
      const lift = groundY - minInitY + 0.01;
      for (let i = 0; i < NODE_COUNT; i++) this.py[i] += lift;
    }

    // Seed initial velocity uniformly across particles in true m/s
    const baseVx = THREE.MathUtils.clamp(initialVel.x, -26, 26);
    const baseVy = THREE.MathUtils.clamp(initialVel.y, -22, 22);
    const baseVz = THREE.MathUtils.clamp(initialVel.z, -26, 26);
    for (let i = 0; i < NODE_COUNT; i++) {
      this.vx[i] = baseVx;
      this.vy[i] = baseVy;
      this.vz[i] = baseVz;
    }

    if (knockbackImpulse && knockbackImpulse.lengthSq() > 0.001) {
      this.applyWeightedImpulse(
        knockbackImpulse.x,
        knockbackImpulse.y,
        knockbackImpulse.z,
        rng,
      );
    } else {
      // Collapse/death slump with small natural asymmetry
      const dirX = -sinY * (0.4 + rng() * 0.5) + (rng() - 0.5) * 0.6;
      const dirZ = -cosY * (0.4 + rng() * 0.5) + (rng() - 0.5) * 0.6;
      this.applyWeightedImpulse(dirX * 2.2, 1.4, dirZ * 2.2, rng);
    }

    this.pelvisWorldPos.set(
      this.px[RAGDOLL_NODE.PELVIS],
      this.py[RAGDOLL_NODE.PELVIS],
      this.pz[RAGDOLL_NODE.PELVIS],
    );
    this.syncPelvisVelFromNodes();
    this.syncRigFromParticles(groundY);
  }

  public addImpulse(ix: number, iy: number, iz: number, seed?: number): void {
    if (!this.active) return;
    const nextSeed =
      typeof seed === 'number' && Number.isFinite(seed) && seed !== 0
        ? seed >>> 0
        : hashSeed(`${this.rngState}:${Math.round(ix * 100)}:${Math.round(iz * 100)}`);
    this.rngState = nextSeed;
    const rng = createSeededRng(nextSeed);

    this.settled = false;
    this.settleTime = 0;
    this.groundedContact = false;
    this.nodeGrounded.fill(0);

    this.applyWeightedImpulse(ix, iy, iz, rng);
    this.syncPelvisVelFromNodes();
  }

  private applyWeightedImpulse(
    rawIx: number,
    rawIy: number,
    rawIz: number,
    rng: () => number,
  ): void {
    const resolved = resolveBallisticImpulse(rawIx, rawIy, rawIz, {
      wasGrounded: this.groundedContact || this.elapsedTime < 0.05,
      allowDownwardSpike: !this.groundedContact && this.elapsedTime > 0.08,
    });

    const ix = resolved.vx;
    const iy = resolved.vy;
    const iz = resolved.vz;
    const hSpeed = resolved.horizSpeed;

    // Normalized lateral perpendicular vector for asymmetric torque / shoulder roll
    let sideX = 1;
    let sideZ = 0;
    if (hSpeed > 0.05) {
      sideX = -iz / hSpeed;
      sideZ = ix / hSpeed;
    }

    // Seeded impact profile: high chest/head hit whips upper torso backward; low hit kicks legs out
    const hitBias = rng(); // 0..1
    const spinSign = rng() < 0.5 ? -1 : 1;
    const spinStrength = Math.min(4.8, 0.9 + hSpeed * 0.22) * spinSign * (0.55 + rng() * 0.65);

    const N = RAGDOLL_NODE;
    for (let i = 0; i < NODE_COUNT; i++) {
      let vx = this.vx[i];
      let vy = this.vy[i];
      let vz = this.vz[i];

      // Differential segment impulse transfer creates real physical rotation & limb lag
      let segWeight = 1.0;
      let segUpBonus = 0;
      if (i === N.CHEST_BASE || i === N.CHEST_FWD) {
        segWeight = hitBias > 0.35 ? 1.12 : 0.94;
        segUpBonus = 0.25;
      } else if (i === N.SHOULDER_L) {
        segWeight = (hitBias > 0.35 ? 1.1 : 0.95) + spinSign * 0.14;
        vx += sideX * spinStrength * 0.55;
        vz += sideZ * spinStrength * 0.55;
      } else if (i === N.SHOULDER_R) {
        segWeight = (hitBias > 0.35 ? 1.1 : 0.95) - spinSign * 0.14;
        vx -= sideX * spinStrength * 0.55;
        vz -= sideZ * spinStrength * 0.55;
      } else if (i === N.HEAD) {
        segWeight = 1.16;
        segUpBonus = 0.45;
        vx += (rng() - 0.5) * Math.min(3.5, hSpeed * 0.25);
        vz += (rng() - 0.5) * Math.min(3.5, hSpeed * 0.25);
      } else if (i === N.ELBOW_L || i === N.ELBOW_R) {
        segWeight = 0.92 + (rng() - 0.5) * 0.28;
        segUpBonus = 0.3 + rng() * 0.8;
        vx += (rng() - 0.5) * 2.6;
        vz += (rng() - 0.5) * 2.6;
      } else if (i === N.HAND_L || i === N.HAND_R) {
        segWeight = 0.82 + (rng() - 0.5) * 0.36;
        segUpBonus = 0.5 + rng() * 1.4;
        vx += (rng() - 0.5) * 3.8;
        vz += (rng() - 0.5) * 3.8;
      } else if (i === N.KNEE_L || i === N.KNEE_R) {
        segWeight = hitBias <= 0.35 ? 1.15 : 0.86 + (rng() - 0.5) * 0.18;
        segUpBonus = hitBias <= 0.35 ? 0.65 : -0.15;
      } else if (i === N.FOOT_L || i === N.FOOT_R) {
        segWeight = hitBias <= 0.35 ? 1.12 : 0.78 + (rng() - 0.5) * 0.22;
        segUpBonus = hitBias <= 0.35 ? 0.9 : -0.25;
        vx += (rng() - 0.5) * 2.2;
        vz += (rng() - 0.5) * 2.2;
      }

      this.vx[i] = THREE.MathUtils.clamp(vx + ix * segWeight, -32, 32);
      this.vy[i] = THREE.MathUtils.clamp(
        iy > 0.2 ? Math.max(vy, iy + segUpBonus) : vy + iy + segUpBonus,
        -24,
        24,
      );
      this.vz[i] = THREE.MathUtils.clamp(vz + iz * segWeight, -32, 32);
    }

    // Immediate small upward lift off the floor on energetic hit so bottom feet don't snag on step 0
    if (iy > 0.6) {
      for (let i = 0; i < NODE_COUNT; i++) {
        this.py[i] += 0.035;
      }
    }
  }

  private syncPelvisVelFromNodes(): void {
    const p = RAGDOLL_NODE.PELVIS;
    const c = RAGDOLL_NODE.CHEST_BASE;
    this.pelvisVel.set(
      this.vx[p] * 0.55 + this.vx[c] * 0.45,
      this.vy[p] * 0.55 + this.vy[c] * 0.45,
      this.vz[p] * 0.55 + this.vz[c] * 0.45,
    );
  }

  public update(dt: number): THREE.Vector3 {
    if (!this.active) return this.pelvisWorldPos;
    const safeDt = Math.min(Math.max(dt, 0.001), 0.05);
    this.elapsedTime += safeDt;

    if (this.settled) {
      return this.pelvisWorldPos;
    }

    const subDt = safeDt / SUBSTEPS;
    const invSubDt = 1 / subDt;
    const maxBound = getActiveWorldMaxBound() - 0.35;

    let stepHadGroundContact = false;
    let maxImpactVelThisFrame = 0;
    let impactNodeIdx = RAGDOLL_NODE.PELVIS;

    for (let step = 0; step < SUBSTEPS; step++) {
      // 1. XPBD Semi-implicit Euler prediction with gravity & aerodynamic damping
      const airDamp = Math.exp(-0.42 * subDt);
      const restDamp = Math.exp(-3.6 * subDt);

      for (let i = 0; i < NODE_COUNT; i++) {
        const damp = this.nodeGrounded[i] ? restDamp : airDamp;
        let vxi = this.vx[i] * damp;
        let vyi = this.vy[i] + GRAVITY * subDt;
        let vzi = this.vz[i] * damp;

        const speedSq = vxi * vxi + vyi * vyi + vzi * vzi;
        if (speedSq > 40 * 40) {
          const s = 40 / Math.sqrt(speedSq);
          vxi *= s;
          vyi *= s;
          vzi *= s;
        }

        this.ox[i] = this.px[i];
        this.oy[i] = this.py[i];
        this.oz[i] = this.pz[i];

        this.px[i] += vxi * subDt;
        this.py[i] += vyi * subDt;
        this.pz[i] += vzi * subDt;
      }

      // 2. Iterative Distance + Anatomical + Chirality Constraints
      for (let iter = 0; iter < CONSTRAINT_ITERS; iter++) {
        this.solveDistanceConstraints();
        this.enforceTorsoChirality();
        this.solveAnatomicalConstraints();
      }

      // 3. Derive XPBD velocities from constrained step delta
      for (let i = 0; i < NODE_COUNT; i++) {
        this.vx[i] = (this.px[i] - this.ox[i]) * invSubDt;
        this.vy[i] = (this.py[i] - this.oy[i]) * invSubDt;
        this.vz[i] = (this.pz[i] - this.oz[i]) * invSubDt;
      }

      // 4. Per-node Terrain, Ramp, Obstacle & Arena Boundary Collisions
      this.nodeGrounded.fill(0);
      for (let i = 0; i < NODE_COUNT; i++) {
        if (this.px[i] < -maxBound) {
          this.px[i] = -maxBound;
          if (this.vx[i] < 0) this.vx[i] = -this.vx[i] * 0.35;
        } else if (this.px[i] > maxBound) {
          this.px[i] = maxBound;
          if (this.vx[i] > 0) this.vx[i] = -this.vx[i] * 0.35;
        }

        if (this.pz[i] < -maxBound) {
          this.pz[i] = -maxBound;
          if (this.vz[i] < 0) this.vz[i] = -this.vz[i] * 0.35;
        } else if (this.pz[i] > maxBound) {
          this.pz[i] = maxBound;
          if (this.vz[i] > 0) this.vz[i] = -this.vz[i] * 0.35;
        }

        // Obstacle bounce on core & limb extremity particles
        if (
          i === RAGDOLL_NODE.PELVIS ||
          i === RAGDOLL_NODE.CHEST_BASE ||
          i === RAGDOLL_NODE.HEAD ||
          i === RAGDOLL_NODE.HAND_L ||
          i === RAGDOLL_NODE.HAND_R ||
          i === RAGDOLL_NODE.FOOT_L ||
          i === RAGDOLL_NODE.FOOT_R
        ) {
          this._scratchPos.x = this.px[i];
          this._scratchPos.y = this.py[i] - this.radius[i];
          this._scratchPos.z = this.pz[i];
          this._scratchVel.x = this.vx[i];
          this._scratchVel.y = this.vy[i];
          this._scratchVel.z = this.vz[i];

          const wallHit = resolveRagdollObstacleBounce(
            this._scratchPos,
            this._scratchVel,
            this.radius[i] + 0.08,
            0.3,
          );
          if (wallHit > 0) {
            this.px[i] = this._scratchPos.x;
            this.pz[i] = this._scratchPos.z;
            this.vx[i] = this._scratchVel.x;
            this.vz[i] = this._scratchVel.z;
            if (wallHit > maxImpactVelThisFrame) {
              maxImpactVelThisFrame = wallHit;
              impactNodeIdx = i;
            }
          }
        }

        // Ground & ramp collision for EVERY single limb/torso particle
        const r = this.radius[i];
        const floorY = getGroundSurfaceY(this.px[i], this.pz[i], this.py[i] + 0.45);
        const minNodeY = floorY + r;
        if (this.py[i] <= minNodeY + 0.002) {
          const vyIn = this.vy[i];
          const impactVy = Math.max(0, -vyIn);
          if (impactVy > maxImpactVelThisFrame) {
            maxImpactVelThisFrame = impactVy;
            impactNodeIdx = i;
          }

          this.py[i] = minNodeY;
          this.nodeGrounded[i] = 1;
          stepHadGroundContact = true;

          // Restitution vs stable resting contact
          if (vyIn < -3.8 && this.bounceCount < 2 && this.elapsedTime < 1.25) {
            this.vy[i] = -vyIn * this.restitution[i];
            if (i === RAGDOLL_NODE.PELVIS || i === RAGDOLL_NODE.CHEST_BASE) {
              this.bounceCount++;
            }
          } else if (this.vy[i] < 0) {
            this.vy[i] = 0;
          }

          // Coulomb + viscous surface friction (eliminates floor sliding)
          let vxi = this.vx[i];
          let vzi = this.vz[i];
          const hSpeed = Math.hypot(vxi, vzi);
          if (hSpeed > 1e-4) {
            const mu = 0.78;
            const normalImp = Math.max(impactVy, 28 * subDt);
            const viscous = Math.exp(-10.5 * subDt);
            const newHSpeed = Math.max(0, (hSpeed - mu * normalImp * 0.45) * viscous);
            const ratio = newHSpeed / hSpeed;
            vxi *= ratio;
            vzi *= ratio;
            if (newHSpeed < 0.05) {
              vxi = 0;
              vzi = 0;
            }
          } else {
            vxi = 0;
            vzi = 0;
          }
          this.vx[i] = vxi;
          this.vz[i] = vzi;
        }
      }

      // Final short projection pass after floor clamping so resting limbs don't stretch or dip underground
      this.solveDistanceConstraints();
      this.enforceTorsoChirality();
      for (let i = 0; i < NODE_COUNT; i++) {
        const floorY = getGroundSurfaceY(this.px[i], this.pz[i], this.py[i] + 0.45);
        if (this.py[i] < floorY + this.radius[i]) {
          this.py[i] = floorY + this.radius[i];
          if (this.vy[i] < 0) this.vy[i] = 0;
        }
      }
    }

    // Track impact events & settle detection
    if (maxImpactVelThisFrame > this.pendingImpactSpeed && maxImpactVelThisFrame > 3.0) {
      this.pendingImpactSpeed = maxImpactVelThisFrame;
      this.pendingImpactPos.set(
        this.px[impactNodeIdx],
        this.py[impactNodeIdx] - this.radius[impactNodeIdx],
        this.pz[impactNodeIdx],
      );
    }

    this.groundedContact = stepHadGroundContact;
    if (stepHadGroundContact) {
      this.settleTime += safeDt;
    } else {
      this.settleTime = 0;
    }

    this.pelvisWorldPos.set(
      this.px[RAGDOLL_NODE.PELVIS],
      this.py[RAGDOLL_NODE.PELVIS],
      this.pz[RAGDOLL_NODE.PELVIS],
    );
    this.syncPelvisVelFromNodes();

    // Check global kinetic energy across all particles before sleeping
    let maxNodeVelSq = 0;
    for (let i = 0; i < NODE_COUNT; i++) {
      const s2 =
        this.vx[i] * this.vx[i] +
        this.vy[i] * this.vy[i] +
        this.vz[i] * this.vz[i];
      if (s2 > maxNodeVelSq) maxNodeVelSq = s2;
    }

    if (this.settleTime > 0.55 && stepHadGroundContact && maxNodeVelSq < 0.045) {
      this.settled = true;
      this.pelvisVel.set(0, 0, 0);
      this.vx.fill(0);
      this.vy.fill(0);
      this.vz.fill(0);
    }

    const groundAtPelvis = getGroundSurfaceY(
      this.pelvisWorldPos.x,
      this.pelvisWorldPos.z,
      this.pelvisWorldPos.y + 0.5,
    );
    this.syncRigFromParticles(groundAtPelvis);
    return this.pelvisWorldPos;
  }

  private solveDistanceConstraints(): void {
    for (let i = 0; i < this.edges.length; i++) {
      const e = this.edges[i];
      const a = e.a;
      const b = e.b;
      const dx = this.px[b] - this.px[a];
      const dy = this.py[b] - this.py[a];
      const dz = this.pz[b] - this.pz[a];
      const dist = Math.hypot(dx, dy, dz);
      if (dist < 1e-6) continue;
      const wa = this.invMass[a];
      const wb = this.invMass[b];
      const wSum = wa + wb;
      if (wSum <= 0) continue;

      const diff = ((dist - e.rest) / dist) * e.stiffness;
      const corrX = dx * diff;
      const corrY = dy * diff;
      const corrZ = dz * diff;

      const fa = wa / wSum;
      const fb = wb / wSum;
      this.px[a] += corrX * fa;
      this.py[a] += corrY * fa;
      this.pz[a] += corrZ * fa;
      this.px[b] -= corrX * fb;
      this.py[b] -= corrY * fb;
      this.pz[b] -= corrZ * fb;
    }
  }

  private enforceTorsoChirality(): void {
    const N = RAGDOLL_NODE;

    // 1. Pelvis chirality: ensure PELVIS_FWD stays on the -Z (forward) side of (HIP_R-HIP_L) x (PELVIS-midHip)
    const hrLx = this.px[N.HIP_R] - this.px[N.HIP_L];
    const hrLy = this.py[N.HIP_R] - this.py[N.HIP_L];
    const hrLz = this.pz[N.HIP_R] - this.pz[N.HIP_L];

    const midHipX = 0.5 * (this.px[N.HIP_L] + this.px[N.HIP_R]);
    const midHipY = 0.5 * (this.py[N.HIP_L] + this.py[N.HIP_R]);
    const midHipZ = 0.5 * (this.pz[N.HIP_L] + this.pz[N.HIP_R]);

    const puX = this.px[N.PELVIS] - midHipX;
    const puY = this.py[N.PELVIS] - midHipY;
    const puZ = this.pz[N.PELVIS] - midHipZ;

    // back = right x up (+Z)
    const pBackX = hrLy * puZ - hrLz * puY;
    const pBackY = hrLz * puX - hrLx * puZ;
    const pBackZ = hrLx * puY - hrLy * puX;
    const pBackLen = Math.hypot(pBackX, pBackY, pBackZ);
    if (pBackLen > 1e-6) {
      const nx = pBackX / pBackLen;
      const ny = pBackY / pBackLen;
      const nz = pBackZ / pBackLen;
      const fx = this.px[N.PELVIS_FWD] - this.px[N.PELVIS];
      const fy = this.py[N.PELVIS_FWD] - this.py[N.PELVIS];
      const fz = this.pz[N.PELVIS_FWD] - this.pz[N.PELVIS];
      const dotBack = fx * nx + fy * ny + fz * nz;
      if (dotBack > 0.02) {
        this.px[N.PELVIS_FWD] -= 2 * dotBack * nx;
        this.py[N.PELVIS_FWD] -= 2 * dotBack * ny;
        this.pz[N.PELVIS_FWD] -= 2 * dotBack * nz;
      }
    }

    // 2. Chest chirality: ensure CHEST_FWD stays on -Z side of (SHOULDER_R-SHOULDER_L) x (midShoulder-CHEST_BASE)
    const srLx = this.px[N.SHOULDER_R] - this.px[N.SHOULDER_L];
    const srLy = this.py[N.SHOULDER_R] - this.py[N.SHOULDER_L];
    const srLz = this.pz[N.SHOULDER_R] - this.pz[N.SHOULDER_L];

    const midShX = 0.5 * (this.px[N.SHOULDER_L] + this.px[N.SHOULDER_R]);
    const midShY = 0.5 * (this.py[N.SHOULDER_L] + this.py[N.SHOULDER_R]);
    const midShZ = 0.5 * (this.pz[N.SHOULDER_L] + this.pz[N.SHOULDER_R]);

    const cuX = midShX - this.px[N.CHEST_BASE];
    const cuY = midShY - this.py[N.CHEST_BASE];
    const cuZ = midShZ - this.pz[N.CHEST_BASE];

    const cBackX = srLy * cuZ - srLz * cuY;
    const cBackY = srLz * cuX - srLx * cuZ;
    const cBackZ = srLx * cuY - srLy * cuX;
    const cBackLen = Math.hypot(cBackX, cBackY, cBackZ);
    if (cBackLen > 1e-6) {
      const nx = cBackX / cBackLen;
      const ny = cBackY / cBackLen;
      const nz = cBackZ / cBackLen;
      const fx = this.px[N.CHEST_FWD] - this.px[N.CHEST_BASE];
      const fy = this.py[N.CHEST_FWD] - this.py[N.CHEST_BASE];
      const fz = this.pz[N.CHEST_FWD] - this.pz[N.CHEST_BASE];
      const dotBack = fx * nx + fy * ny + fz * nz;
      if (dotBack > 0.02) {
        this.px[N.CHEST_FWD] -= 2 * dotBack * nx;
        this.py[N.CHEST_FWD] -= 2 * dotBack * ny;
        this.pz[N.CHEST_FWD] -= 2 * dotBack * nz;
      }
    }
  }

  private computeChestBasis(): boolean {
    const N = RAGDOLL_NODE;
    this._cRight.set(
      this.px[N.SHOULDER_R] - this.px[N.SHOULDER_L],
      this.py[N.SHOULDER_R] - this.py[N.SHOULDER_L],
      this.pz[N.SHOULDER_R] - this.pz[N.SHOULDER_L],
    );
    if (this._cRight.lengthSq() < 1e-6) return false;
    this._cRight.normalize();

    const midShX = 0.5 * (this.px[N.SHOULDER_L] + this.px[N.SHOULDER_R]);
    const midShY = 0.5 * (this.py[N.SHOULDER_L] + this.py[N.SHOULDER_R]);
    const midShZ = 0.5 * (this.pz[N.SHOULDER_L] + this.pz[N.SHOULDER_R]);

    this._cUp.set(
      midShX - this.px[N.CHEST_BASE],
      midShY - this.py[N.CHEST_BASE],
      midShZ - this.pz[N.CHEST_BASE],
    );
    if (this._cUp.lengthSq() < 1e-6) return false;
    this._cUp.normalize();

    // back = right x up
    this._cBack.crossVectors(this._cRight, this._cUp);
    if (this._cBack.lengthSq() < 1e-6) return false;
    this._cBack.normalize();
    this._cRight.crossVectors(this._cUp, this._cBack).normalize();
    return true;
  }

  private computePelvisBasis(): boolean {
    const N = RAGDOLL_NODE;
    this._vRight.set(
      this.px[N.HIP_R] - this.px[N.HIP_L],
      this.py[N.HIP_R] - this.py[N.HIP_L],
      this.pz[N.HIP_R] - this.pz[N.HIP_L],
    );
    if (this._vRight.lengthSq() < 1e-6) return false;
    this._vRight.normalize();

    this._vFwd.set(
      this.px[N.PELVIS_FWD] - this.px[N.PELVIS],
      this.py[N.PELVIS_FWD] - this.py[N.PELVIS],
      this.pz[N.PELVIS_FWD] - this.pz[N.PELVIS],
    );
    if (this._vFwd.lengthSq() < 1e-6) return false;
    this._vFwd.normalize();

    // right x fwd = up (because (+X) x (-Z) = +Y)
    this._vUp.crossVectors(this._vRight, this._vFwd);
    if (this._vUp.lengthSq() < 1e-6) return false;
    this._vUp.normalize();
    this._vBack.crossVectors(this._vRight, this._vUp).normalize();
    this._vRight.crossVectors(this._vUp, this._vBack).normalize();
    return true;
  }

  private constrainDistance(a: number, b: number, minDist: number, maxDist: number, stiffness = 0.85): void {
    const dx = this.px[b] - this.px[a];
    const dy = this.py[b] - this.py[a];
    const dz = this.pz[b] - this.pz[a];
    const dist = Math.hypot(dx, dy, dz);
    if (dist < 1e-6) return;

    let target = dist;
    if (dist < minDist) target = minDist;
    else if (dist > maxDist) target = maxDist;
    else return;

    const wa = this.invMass[a];
    const wb = this.invMass[b];
    const wSum = wa + wb;
    if (wSum <= 0) return;

    const diff = ((dist - target) / dist) * stiffness;
    const fa = wa / wSum;
    const fb = wb / wSum;
    this.px[a] += dx * diff * fa;
    this.py[a] += dy * diff * fa;
    this.pz[a] += dz * diff * fa;
    this.px[b] -= dx * diff * fb;
    this.py[b] -= dy * diff * fb;
    this.pz[b] -= dz * diff * fb;
  }

  private constrainCone(
    pivotX: number,
    pivotY: number,
    pivotZ: number,
    nodeIdx: number,
    boneLen: number,
    axisX: number,
    axisY: number,
    axisZ: number,
    minCosAngle: number,
    stiffness = 0.72,
  ): void {
    const dx = this.px[nodeIdx] - pivotX;
    const dy = this.py[nodeIdx] - pivotY;
    const dz = this.pz[nodeIdx] - pivotZ;
    const len = Math.hypot(dx, dy, dz);
    if (len < 1e-6) return;

    const ux = dx / len;
    const uy = dy / len;
    const uz = dz / len;
    const dot = ux * axisX + uy * axisY + uz * axisZ;
    if (dot >= minCosAngle) return;

    // Project onto cone boundary tangent to axis
    const perpX = ux - axisX * dot;
    const perpY = uy - axisY * dot;
    const perpZ = uz - axisZ * dot;
    const perpLen = Math.hypot(perpX, perpY, perpZ);
    const sinCone = Math.sqrt(Math.max(0, 1 - minCosAngle * minCosAngle));

    let tx: number;
    let ty: number;
    let tz: number;
    if (perpLen > 1e-5) {
      const s = sinCone / perpLen;
      tx = axisX * minCosAngle + perpX * s;
      ty = axisY * minCosAngle + perpY * s;
      tz = axisZ * minCosAngle + perpZ * s;
    } else {
      tx = axisX;
      ty = axisY;
      tz = axisZ;
    }

    const goalX = pivotX + tx * boneLen;
    const goalY = pivotY + ty * boneLen;
    const goalZ = pivotZ + tz * boneLen;
    this.px[nodeIdx] += (goalX - this.px[nodeIdx]) * stiffness;
    this.py[nodeIdx] += (goalY - this.py[nodeIdx]) * stiffness;
    this.pz[nodeIdx] += (goalZ - this.pz[nodeIdx]) * stiffness;
  }

  private solveAnatomicalConstraints(): void {
    const N = RAGDOLL_NODE;
    if (!this.computePelvisBasis() || !this.computeChestBasis()) return;

    // 1. Spine bend limit: keep chest axis within ~38° cone of pelvis up & twist within ~34°
    const spineConeX = this._vUp.x;
    const spineConeY = this._vUp.y;
    const spineConeZ = this._vUp.z;
    // Softly align chest shoulders to pelvis cone (prevents 180° torso jackknife)
    const dotSpine = this._cUp.dot(this._vUp);
    if (dotSpine < 0.78) {
      const pull = (0.78 - dotSpine) * 0.24;
      const corrX = (spineConeX - this._cUp.x) * pull;
      const corrY = (spineConeY - this._cUp.y) * pull;
      const corrZ = (spineConeZ - this._cUp.z) * pull;
      this.px[N.SHOULDER_L] += corrX;
      this.py[N.SHOULDER_L] += corrY;
      this.pz[N.SHOULDER_L] += corrZ;
      this.px[N.SHOULDER_R] += corrX;
      this.py[N.SHOULDER_R] += corrY;
      this.pz[N.SHOULDER_R] += corrZ;
      this.px[N.CHEST_FWD] += corrX;
      this.py[N.CHEST_FWD] += corrY;
      this.pz[N.CHEST_FWD] += corrZ;
    }
    // Twist limit between hips and shoulders
    const dotTwist = this._cRight.dot(this._vRight);
    if (dotTwist < 0.78) {
      const tPull = (0.78 - dotTwist) * 0.16;
      const sideBiasX = (this._vRight.x - this._cRight.x) * tPull;
      const sideBiasY = (this._vRight.y - this._cRight.y) * tPull;
      const sideBiasZ = (this._vRight.z - this._cRight.z) * tPull;
      this.px[N.SHOULDER_R] += sideBiasX;
      this.py[N.SHOULDER_R] += sideBiasY;
      this.pz[N.SHOULDER_R] += sideBiasZ;
      this.px[N.SHOULDER_L] -= sideBiasX;
      this.py[N.SHOULDER_L] -= sideBiasY;
      this.pz[N.SHOULDER_L] -= sideBiasZ;
    }

    // 2. Neck & Head constraint: exact 0.28m distance from neck + ~46° anatomical neck cone
    const neckX = this.px[N.CHEST_BASE] + this._cUp.x * 0.42;
    const neckY = this.py[N.CHEST_BASE] + this._cUp.y * 0.42;
    const neckZ = this.pz[N.CHEST_BASE] + this._cUp.z * 0.42;
    const hdx = this.px[N.HEAD] - neckX;
    const hdy = this.py[N.HEAD] - neckY;
    const hdz = this.pz[N.HEAD] - neckZ;
    const hDist = Math.hypot(hdx, hdy, hdz);
    if (hDist > 1e-6) {
      const diff = (hDist - 0.28) / hDist;
      this.px[N.HEAD] -= hdx * diff * 0.85;
      this.py[N.HEAD] -= hdy * diff * 0.85;
      this.pz[N.HEAD] -= hdz * diff * 0.85;
      this.px[N.SHOULDER_L] += hdx * diff * 0.07;
      this.py[N.SHOULDER_L] += hdy * diff * 0.07;
      this.pz[N.SHOULDER_L] += hdz * diff * 0.07;
      this.px[N.SHOULDER_R] += hdx * diff * 0.07;
      this.py[N.SHOULDER_R] += hdy * diff * 0.07;
      this.pz[N.SHOULDER_R] += hdz * diff * 0.07;
    }
    this.constrainCone(
      neckX,
      neckY,
      neckZ,
      N.HEAD,
      0.28,
      this._cUp.x,
      this._cUp.y,
      this._cUp.z,
      0.69, // ~46° cone
      0.75,
    );

    // 3. Arms: shoulder cone, torso exclusion, and elbow anti-hyperextension
    const chestMidX = this.px[N.CHEST_BASE] + this._cUp.x * 0.22;
    const chestMidY = this.py[N.CHEST_BASE] + this._cUp.y * 0.22;
    const chestMidZ = this.pz[N.CHEST_BASE] + this._cUp.z * 0.22;

    for (const side of [-1, 1] as const) {
      const shIdx = side < 0 ? N.SHOULDER_L : N.SHOULDER_R;
      const elIdx = side < 0 ? N.ELBOW_L : N.ELBOW_R;
      const haIdx = side < 0 ? N.HAND_L : N.HAND_R;

      // Prefer natural outward + downward + forward shoulder workspace
      const coneAx =
        this._cRight.x * (side * 0.42) - this._cUp.x * 0.65 - this._cBack.x * 0.35;
      const coneAy =
        this._cRight.y * (side * 0.42) - this._cUp.y * 0.65 - this._cBack.y * 0.35;
      const coneAz =
        this._cRight.z * (side * 0.42) - this._cUp.z * 0.65 - this._cBack.z * 0.35;
      const coneALen = Math.hypot(coneAx, coneAy, coneAz) || 1;
      this.constrainCone(
        this.px[shIdx],
        this.py[shIdx],
        this.pz[shIdx],
        elIdx,
        0.24,
        coneAx / coneALen,
        coneAy / coneALen,
        coneAz / coneALen,
        -0.18, // ~100° half-angle
        0.52,
      );

      // Keep elbow & hand outside chest core cylinder
      this.pushNodeOutOfSphere(elIdx, chestMidX, chestMidY, chestMidZ, 0.26, 0.7);
      this.pushNodeOutOfSphere(haIdx, chestMidX, chestMidY, chestMidZ, 0.25, 0.7);

      // Elbow flexion bounds: prevent extreme folding (< 0.23m) or backward hyperextension
      this.constrainDistance(shIdx, haIdx, 0.23, 0.58, 0.78);

      const uX = this.px[elIdx] - this.px[shIdx];
      const uY = this.py[elIdx] - this.py[shIdx];
      const uZ = this.pz[elIdx] - this.pz[shIdx];
      const fX = this.px[haIdx] - this.px[elIdx];
      const fY = this.py[haIdx] - this.py[elIdx];
      const fZ = this.pz[haIdx] - this.pz[elIdx];
      const uLen = Math.hypot(uX, uY, uZ) || 1;
      const fLen = Math.hypot(fX, fY, fZ) || 1;

      // Forearm shouldn't bend sharply backward behind chest back (+_cBack)
      const backBend = (fX / fLen) * this._cBack.x + (fY / fLen) * this._cBack.y + (fZ / fLen) * this._cBack.z;
      const upperAlign = (uX / uLen) * (fX / fLen) + (uY / uLen) * (fY / fLen) + (uZ / uLen) * (fZ / fLen);
      if (backBend > 0.35 && upperAlign < 0.72) {
        const fix = (backBend - 0.35) * 0.16;
        this.px[haIdx] -= this._cBack.x * fix;
        this.py[haIdx] -= this._cBack.y * fix;
        this.pz[haIdx] -= this._cBack.z * fix;
      }
    }

    // 4. Legs: hip cone, anti-crossover separation, and knee backward-only hinge
    for (const side of [-1, 1] as const) {
      const hipIdx = side < 0 ? N.HIP_L : N.HIP_R;
      const kneeIdx = side < 0 ? N.KNEE_L : N.KNEE_R;
      const footIdx = side < 0 ? N.FOOT_L : N.FOOT_R;

      // Natural hip cone: downward + slightly forward + slightly outward
      const hConeAx =
        this._vRight.x * (side * 0.18) - this._vUp.x * 0.88 - this._vBack.x * 0.38;
      const hConeAy =
        this._vRight.y * (side * 0.18) - this._vUp.y * 0.88 - this._vBack.y * 0.38;
      const hConeAz =
        this._vRight.z * (side * 0.18) - this._vUp.z * 0.88 - this._vBack.z * 0.38;
      const hLen = Math.hypot(hConeAx, hConeAy, hConeAz) || 1;
      this.constrainCone(
        this.px[hipIdx],
        this.py[hipIdx],
        this.pz[hipIdx],
        kneeIdx,
        0.36,
        hConeAx / hLen,
        hConeAy / hLen,
        hConeAz / hLen,
        0.08, // ~85° cone
        0.65,
      );

      // Minimum hip-to-foot length prevents thigh/shin collapsing through each other
      this.constrainDistance(hipIdx, footIdx, 0.32, 0.81, 0.85);

      // Real human knee bends backward (+pelvisBack), NEVER forward (-pelvisBack)
      const thX = this.px[kneeIdx] - this.px[hipIdx];
      const thY = this.py[kneeIdx] - this.py[hipIdx];
      const thZ = this.pz[kneeIdx] - this.pz[hipIdx];
      const shX = this.px[footIdx] - this.px[kneeIdx];
      const shY = this.py[footIdx] - this.py[kneeIdx];
      const shZ = this.pz[footIdx] - this.pz[kneeIdx];
      const thLen = Math.hypot(thX, thY, thZ) || 1;
      const shLen = Math.hypot(shX, shY, shZ) || 1;

      const shinDotFwd =
        (shX / shLen) * -this._vBack.x +
        (shY / shLen) * -this._vBack.y +
        (shZ / shLen) * -this._vBack.z;
      const thighDotFwd =
        (thX / thLen) * -this._vBack.x +
        (thY / thLen) * -this._vBack.y +
        (thZ / thLen) * -this._vBack.z;

      // Forward-bent knee occurs when shin points significantly MORE forward than thigh
      if (shinDotFwd > thighDotFwd + 0.18) {
        const excess = shinDotFwd - (thighDotFwd + 0.18);
        const pushBack = excess * 0.28;
        this.px[footIdx] += this._vBack.x * pushBack;
        this.py[footIdx] += this._vBack.y * pushBack;
        this.pz[footIdx] += this._vBack.z * pushBack;
      }
    }

    // Leg separation so left and right limbs don't overlap each other
    this.constrainDistance(N.KNEE_L, N.KNEE_R, 0.21, 1.5, 0.72);
    this.constrainDistance(N.FOOT_L, N.FOOT_R, 0.20, 2.0, 0.65);
  }

  private pushNodeOutOfSphere(
    nodeIdx: number,
    cx: number,
    cy: number,
    cz: number,
    minDist: number,
    stiffness: number,
  ): void {
    const dx = this.px[nodeIdx] - cx;
    const dy = this.py[nodeIdx] - cy;
    const dz = this.pz[nodeIdx] - cz;
    const dSq = dx * dx + dy * dy + dz * dz;
    if (dSq >= minDist * minDist || dSq < 1e-8) return;
    const d = Math.sqrt(dSq);
    const push = ((minDist - d) / d) * stiffness;
    this.px[nodeIdx] += dx * push;
    this.py[nodeIdx] += dy * push;
    this.pz[nodeIdx] += dz * push;
  }

  private buildMatrixFromAxes(
    xAxis: THREE.Vector3,
    yAxis: THREE.Vector3,
    zAxis: THREE.Vector3,
    outQuat: THREE.Quaternion,
  ): void {
    this._mat.makeBasis(xAxis, yAxis, zAxis);
    outQuat.setFromRotationMatrix(this._mat);
  }

  private aimDownBoneLocal(
    childX: number,
    childY: number,
    childZ: number,
    parentX: number,
    parentY: number,
    parentZ: number,
    parentWorldQuatInv: THREE.Quaternion,
    backHintWorld: THREE.Vector3,
    outLocalQuat: THREE.Quaternion,
  ): void {
    // Direction from parent pivot -> child in local parent coordinates
    this._vA.set(childX - parentX, childY - parentY, childZ - parentZ);
    if (this._vA.lengthSq() < 1e-8) {
      outLocalQuat.identity();
      return;
    }
    this._vA.normalize().applyQuaternion(parentWorldQuatInv);

    // Rest bone points along local -Y -> local +Y must align with -dirLocal
    this._vUp.set(-this._vA.x, -this._vA.y, -this._vA.z);

    // Twist reference: align local +Z (back) with parent-transformed backHintWorld
    this._vB.copy(backHintWorld).applyQuaternion(parentWorldQuatInv);
    this._vRight.crossVectors(this._vUp, this._vB);
    if (this._vRight.lengthSq() < 1e-5) {
      // Fallback perpendicular to local +Y when bone aligns parallel to backHint
      this._vB.set(1, 0, 0);
      this._vRight.crossVectors(this._vUp, this._vB);
      if (this._vRight.lengthSq() < 1e-5) {
        this._vB.set(0, 1, 0);
        this._vRight.crossVectors(this._vUp, this._vB);
      }
      this._vRight.normalize();
    } else {
      this._vRight.normalize();
    }
    this._vBack.crossVectors(this._vRight, this._vUp).normalize();
    this._vRight.crossVectors(this._vUp, this._vBack).normalize();

    this.buildMatrixFromAxes(this._vRight, this._vUp, this._vBack, outLocalQuat);
  }

  private syncRigFromParticles(groundY: number): void {
    const N = RAGDOLL_NODE;
    if (!this.computePelvisBasis() || !this.computeChestBasis()) return;

    this.buildMatrixFromAxes(this._vRight, this._vUp, this._vBack, this._qPelvisWorld);
    this.buildMatrixFromAxes(this._cRight, this._cUp, this._cBack, this._qChestWorld);

    // Position root at ground beneath pelvis, zero root/bodyPivot rotations so pelvis quaternion is world-aligned
    this.rig.root.position.set(this.px[N.PELVIS], groundY, this.pz[N.PELVIS]);
    this.rig.root.rotation.set(0, 0, 0);
    this.rig.bodyPivot.rotation.set(0, 0, 0);
    this.rig.bodyPivot.scale.set(1, 1, 1);

    this.rig.pelvis.position.set(0, this.py[N.PELVIS] - groundY, 0);
    this.rig.pelvis.quaternion.copy(this._qPelvisWorld);

    // Distribute spine bend/twist cleanly across waist (45%) & chest (55%)
    this._qPelvisInv.copy(this._qPelvisWorld).invert();
    this._qSpine.multiplyQuaternions(this._qPelvisInv, this._qChestWorld);
    this.rig.waist.quaternion.slerpQuaternions(IDENTITY_QUAT, this._qSpine, 0.45);
    this.rig.chest.quaternion.slerpQuaternions(IDENTITY_QUAT, this._qSpine, 0.55);

    // Head orientation from neck -> head center (+Y local)
    const neckX = this.px[N.CHEST_BASE] + this._cUp.x * 0.42;
    const neckY = this.py[N.CHEST_BASE] + this._cUp.y * 0.42;
    const neckZ = this.pz[N.CHEST_BASE] + this._cUp.z * 0.42;
    this._vA.set(this.px[N.HEAD] - neckX, this.py[N.HEAD] - neckY, this.pz[N.HEAD] - neckZ);
    if (this._vA.lengthSq() > 1e-6) {
      this._vA.normalize();
      this._vRight.crossVectors(this._vA, this._cBack);
      if (this._vRight.lengthSq() < 1e-5) {
        this._vRight.copy(this._cRight);
      } else {
        this._vRight.normalize();
      }
      this._vBack.crossVectors(this._vRight, this._vA).normalize();
      this._vRight.crossVectors(this._vA, this._vBack).normalize();
      this.buildMatrixFromAxes(this._vRight, this._vA, this._vBack, this._qHeadWorld);
      this._qChestInv.copy(this._qChestWorld).invert();
      this.rig.head.quaternion.multiplyQuaternions(this._qChestInv, this._qHeadWorld);
    } else {
      this.rig.head.quaternion.identity();
    }

    this._qChestInv.copy(this._qChestWorld).invert();

    // Left Arm
    this.aimDownBoneLocal(
      this.px[N.ELBOW_L],
      this.py[N.ELBOW_L],
      this.pz[N.ELBOW_L],
      this.px[N.SHOULDER_L],
      this.py[N.SHOULDER_L],
      this.pz[N.SHOULDER_L],
      this._qChestInv,
      this._cBack,
      this._qBoneLocal,
    );
    this.rig.leftUpperArm.quaternion.copy(this._qBoneLocal);
    this._qUpperWorld.multiplyQuaternions(this._qChestWorld, this._qBoneLocal);
    this._qParentInv.copy(this._qUpperWorld).invert();
    this.aimDownBoneLocal(
      this.px[N.HAND_L],
      this.py[N.HAND_L],
      this.pz[N.HAND_L],
      this.px[N.ELBOW_L],
      this.py[N.ELBOW_L],
      this.pz[N.ELBOW_L],
      this._qParentInv,
      this._cBack,
      this._qBoneLocal,
    );
    this.rig.leftLowerArm.quaternion.copy(this._qBoneLocal);
    this.rig.leftHand.quaternion.set(0, 0, 0, 1);

    // Right Arm
    this.aimDownBoneLocal(
      this.px[N.ELBOW_R],
      this.py[N.ELBOW_R],
      this.pz[N.ELBOW_R],
      this.px[N.SHOULDER_R],
      this.py[N.SHOULDER_R],
      this.pz[N.SHOULDER_R],
      this._qChestInv,
      this._cBack,
      this._qBoneLocal,
    );
    this.rig.rightUpperArm.quaternion.copy(this._qBoneLocal);
    this._qUpperWorld.multiplyQuaternions(this._qChestWorld, this._qBoneLocal);
    this._qParentInv.copy(this._qUpperWorld).invert();
    this.aimDownBoneLocal(
      this.px[N.HAND_R],
      this.py[N.HAND_R],
      this.pz[N.HAND_R],
      this.px[N.ELBOW_R],
      this.py[N.ELBOW_R],
      this.pz[N.ELBOW_R],
      this._qParentInv,
      this._cBack,
      this._qBoneLocal,
    );
    this.rig.rightLowerArm.quaternion.copy(this._qBoneLocal);
    this.rig.rightHand.quaternion.set(0, 0, 0, 1);

    // Recompute pelvis world inverse for leg local aiming
    if (this.computePelvisBasis()) {
      this._qPelvisInv.copy(this._qPelvisWorld).invert();

      // Left Leg
      this.aimDownBoneLocal(
        this.px[N.KNEE_L],
        this.py[N.KNEE_L],
        this.pz[N.KNEE_L],
        this.px[N.HIP_L],
        this.py[N.HIP_L],
        this.pz[N.HIP_L],
        this._qPelvisInv,
        this._vBack,
        this._qBoneLocal,
      );
      this.rig.leftUpperLeg.quaternion.copy(this._qBoneLocal);
      this._qParentWorld.multiplyQuaternions(this._qPelvisWorld, this._qBoneLocal);
      this._qParentInv.copy(this._qParentWorld).invert();
      this.aimDownBoneLocal(
        this.px[N.FOOT_L],
        this.py[N.FOOT_L],
        this.pz[N.FOOT_L],
        this.px[N.KNEE_L],
        this.py[N.KNEE_L],
        this.pz[N.KNEE_L],
        this._qParentInv,
        this._vBack,
        this._qBoneLocal,
      );
      this.rig.leftLowerLeg.quaternion.copy(this._qBoneLocal);
      this.rig.leftFoot.rotation.set(this.groundedContact ? 0.14 : 0.34, 0, 0);

      // Right Leg
      this.aimDownBoneLocal(
        this.px[N.KNEE_R],
        this.py[N.KNEE_R],
        this.pz[N.KNEE_R],
        this.px[N.HIP_R],
        this.py[N.HIP_R],
        this.pz[N.HIP_R],
        this._qPelvisInv,
        this._vBack,
        this._qBoneLocal,
      );
      this.rig.rightUpperLeg.quaternion.copy(this._qBoneLocal);
      this._qParentWorld.multiplyQuaternions(this._qPelvisWorld, this._qBoneLocal);
      this._qParentInv.copy(this._qParentWorld).invert();
      this.aimDownBoneLocal(
        this.px[N.FOOT_R],
        this.py[N.FOOT_R],
        this.pz[N.FOOT_R],
        this.px[N.KNEE_R],
        this.py[N.KNEE_R],
        this.pz[N.KNEE_R],
        this._qParentInv,
        this._vBack,
        this._qBoneLocal,
      );
      this.rig.rightLowerLeg.quaternion.copy(this._qBoneLocal);
      this.rig.rightFoot.rotation.set(this.groundedContact ? 0.14 : 0.34, 0, 0);
    }

    this.rig.root.updateMatrixWorld(true);
  }

  /** Captures current ragdoll pose right before reset() so recovery blends smoothly into animator. */
  public captureRecoveryPose(): void {
    this.hasRecoverySnapshot = true;
    this.recRootPos.copy(this.rig.root.position);
    this.recPelvisPos.copy(this.rig.pelvis.position);
    const bones = this.getBoneArray();
    for (let i = 0; i < BONE_COUNT; i++) {
      this.recQuats[i].copy(bones[i].quaternion);
    }
  }

  /**
   * Call right after CharacterAnimator.update() during recovery blend (weight 1 -> 0).
   * Smoothly slerps rig bones & pelvis height from captured ragdoll pose to live animated pose.
   */
  public applyRecoveryBlend(ragdollWeight: number): void {
    if (!this.hasRecoverySnapshot) return;
    const w = THREE.MathUtils.clamp(ragdollWeight, 0, 1);
    if (w <= 0.001) {
      this.hasRecoverySnapshot = false;
      return;
    }
    const ease = w * w * (3 - 2 * w);
    const bones = this.getBoneArray();
    for (let i = 0; i < BONE_COUNT; i++) {
      this._qBlendTmp.copy(bones[i].quaternion);
      bones[i].quaternion.slerpQuaternions(this._qBlendTmp, this.recQuats[i], ease);
    }
    // Blend pelvis vertical height cleanly from ground lying position up to standing hip height (0.88)
    this.rig.pelvis.position.y = THREE.MathUtils.lerp(
      this.rig.pelvis.position.y,
      this.recPelvisPos.y,
      ease,
    );
  }

  private _bonesCache: THREE.Group[] | null = null;
  private getBoneArray(): THREE.Group[] {
    if (!this._bonesCache) {
      this._bonesCache = [
        this.rig.bodyPivot,
        this.rig.pelvis,
        this.rig.waist,
        this.rig.chest,
        this.rig.head,
        this.rig.leftUpperArm,
        this.rig.leftLowerArm,
        this.rig.leftHand,
        this.rig.rightUpperArm,
        this.rig.rightLowerArm,
        this.rig.rightHand,
        this.rig.leftUpperLeg,
        this.rig.leftLowerLeg,
        this.rig.rightUpperLeg,
        this.rig.rightLowerLeg,
      ];
    }
    return this._bonesCache;
  }

  public isPushComplete(): boolean {
    if (!this.active) return true;
    const horizSpeed = Math.hypot(this.pelvisVel.x, this.pelvisVel.z);
    return this.groundedContact && this.settleTime >= 0.16 && horizSpeed < 0.42;
  }

  public reset(): void {
    this.active = false;
    this.elapsedTime = 0;
    this.settleTime = 0;
    this.groundedContact = false;
    this.settled = false;
    this.bounceCount = 0;
    this.pendingImpactSpeed = 0;
    this.nodeGrounded.fill(0);
    this.pelvisVel.set(0, 0, 0);
    this.rig.bodyPivot.scale.set(1, 1, 1);
    this.rig.bodyPivot.rotation.set(0, 0, 0);
    this.rig.pelvis.position.set(0, 0.88, 0);
    this.rig.pelvis.rotation.set(0, 0, 0, 'XYZ');
    this.rig.waist.rotation.set(0, 0, 0);
    this.rig.chest.rotation.set(0, 0, 0);
    this.rig.head.rotation.set(0, 0, 0);
    this.rig.leftUpperArm.rotation.set(0, 0, 0);
    this.rig.leftLowerArm.rotation.set(0, 0, 0);
    this.rig.leftHand.rotation.set(0, 0, 0);
    this.rig.rightUpperArm.rotation.set(0, 0, 0);
    this.rig.rightLowerArm.rotation.set(0, 0, 0);
    this.rig.rightHand.rotation.set(0, 0, 0);
    this.rig.leftUpperLeg.rotation.set(0, 0, 0);
    this.rig.leftLowerLeg.rotation.set(0, 0, 0);
    this.rig.leftFoot.rotation.set(0, 0, 0);
    this.rig.rightUpperLeg.rotation.set(0, 0, 0);
    this.rig.rightLowerLeg.rotation.set(0, 0, 0);
    this.rig.rightFoot.rotation.set(0, 0, 0);
  }
}
