import * as THREE from "three";
import { OrbitControls } from "/static/vendor/OrbitControls.js";

const $ = (id) => document.getElementById(id);

// --- UI bindings -------------------------------------------------------------
$("maxPersons").oninput = (e) => {
  $("maxPVal").textContent = e.target.value === "0" ? "自动" : `${e.target.value} 人`;
};
$("smooth").oninput = (e) => ($("smoothVal").textContent = Number(e.target.value).toFixed(1));

async function refreshBadges() {
  const s = await (await fetch("/api/status")).json();
  const el = $("sysBadges");
  el.innerHTML = `
    <span class="badge ok">计算设备: ${s.device.toUpperCase()}</span>
    <span class="badge ${s.blender ? "ok" : ""}">Blender FBX: ${s.blender ? "已就绪" : "未找到"}</span>
    <span class="badge ${s.sam3d_available ? "ok" : ""}">${s.sam3d_available ? "SAM 3D Body: 已就绪" : "引擎: MediaPipe Heavy"}</span>
  `;
}
refreshBadges();

// --- Three.js 3D mannequin scene --------------------------------------------
const root = $("threeRoot");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
root.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f16);
scene.fog = new THREE.Fog(0x0b0f16, 8, 22);

const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 60);
camera.position.set(0, 1.5, 3.6);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.95, 0);
controls.enableDamping = true;

scene.add(new THREE.HemisphereLight(0xdbe7ff, 0x222832, 0.95));
const dir = new THREE.DirectionalLight(0xffffff, 1.15);
dir.position.set(2.5, 5, 3.5);
dir.castShadow = true;
dir.shadow.mapSize.set(1024, 1024);
scene.add(dir);

const grid = new THREE.GridHelper(10, 20, 0x2d3748, 0x1a202c);
scene.add(grid);

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(20, 20),
  new THREE.ShadowMaterial({ opacity: 0.32 })
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

function onResize() {
  const w = root.clientWidth || 600;
  const h = root.clientHeight || 400;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", onResize);
setTimeout(onResize, 20);

// --- Build articulated white-mannequin per person ---------------------------
const unitSphere = new THREE.SphereGeometry(1, 16, 12);
const unitCyl = new THREE.CylinderGeometry(0.85, 1.0, 1, 14, 1);
const upY = new THREE.Vector3(0, 1, 0);

const THICK = {
  LeftShoulder: 0.25, RightShoulder: 0.25,
  LeftArm: 0.19, RightArm: 0.19,
  LeftForeArm: 0.15, RightForeArm: 0.15,
  LeftHand: 0.22, RightHand: 0.22,
  LeftUpLeg: 0.22, RightUpLeg: 0.22,
  LeftLeg: 0.15, RightLeg: 0.15,
  LeftFoot: 0.20, RightFoot: 0.20,
};

let motionData = null;
let mannequins = [];
let curFrame = 0;
let playing = true;
let lastTime = performance.now();

function clearMannequins() {
  for (const m of mannequins) scene.remove(m.group);
  mannequins = [];
}

function buildMannequins(data) {
  clearMannequins();
  const J = data.joint_names;
  const ji = Object.fromEntries(J.map((n, i) => [n, i]));

  for (const p of data.persons) {
    const group = new THREE.Group();
    const baseColor = new THREE.Color(p.color);
    const whiteMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(0xeef2f8).lerp(baseColor, 0.22),
      roughness: 0.42,
      metalness: 0.06,
    });
    const accentMat = new THREE.MeshStandardMaterial({
      color: baseColor,
      roughness: 0.35,
      metalness: 0.1,
    });

    // Reference shoulder width from rest offsets
    const shWidth = Math.max(0.24, Math.hypot(...p.offsets[ji.LeftArm]) * 2.1 || 0.34);

    // Joint spheres
    const joints = J.map((name) => {
      const isFinger = name.includes("Hand") && name !== "LeftHand" && name !== "RightHand";
      const isEnd = name.endsWith("_End");
      const r = isEnd ? 0.006 : isFinger ? 0.008 : name === "Head" ? shWidth * 0.30 : shWidth * 0.095;
      const m = new THREE.Mesh(unitSphere, name === "Hips" || name === "Spine2" ? accentMat : whiteMat);
      if (name === "Head") m.scale.set(r * 0.85, r * 1.05, r * 0.95);
      else m.scale.setScalar(r);
      m.castShadow = !isFinger;
      group.add(m);
      return m;
    });

    // Nose/visor on the head to clearly show facing direction (+Z in bone frame)
    const visor = new THREE.Mesh(unitSphere, accentMat);
    const hr = shWidth * 0.30;
    visor.scale.set(hr * 0.55, hr * 0.16, hr * 0.22);
    group.add(visor);

    // Limb & torso segments for every (parent, child) bone
    const limbs = data.bones.map(([pa, ch]) => {
      const pName = J[pa], cName = J[ch];
      const isTorso = ["Hips", "Spine", "Spine1", "Spine2"].includes(pName) &&
                      ["Spine", "Spine1", "Spine2", "Neck"].includes(cName);
      const isFinger = cName.includes("Hand") && cName !== "LeftHand" && cName !== "RightHand";
      const mesh = new THREE.Mesh(isTorso ? unitSphere : unitCyl, whiteMat);
      mesh.castShadow = !isFinger;
      group.add(mesh);
      return { pa, ch, pName, cName, isTorso, isFinger, mesh };
    });

    scene.add(group);
    mannequins.push({ person: p, group, joints, limbs, visor, shWidth, ji });
  }
}

function setFrame(f) {
  if (!motionData) return;
  curFrame = ((f % motionData.total_frames) + motionData.total_frames) % motionData.total_frames;
  $("frameSlider").value = curFrame;
  $("frameLabel").textContent = `帧 ${curFrame + 1} / ${motionData.total_frames}`;

  const vA = new THREE.Vector3(), vB = new THREE.Vector3(), dirV = new THREE.Vector3();
  const qTmp = new THREE.Quaternion();

  for (const m of mannequins) {
    const { person, joints, limbs, visor, shWidth, ji } = m;
    const t = curFrame - person.frame_start;
    if (t < 0 || t >= person.num_frames) {
      m.group.visible = false;
      continue;
    }
    m.group.visible = true;
    const P = person.pos[t];
    const Q = person.quat[t];

    for (let j = 0; j < joints.length; j++) {
      const [x, y, z] = P[j];
      if (j === ji.Head) {
        // Place the head sphere halfway between Head and HeadTop_End
        const [tx, ty, tz] = P[ji.HeadTop_End];
        joints[j].position.set(0.45 * x + 0.55 * tx, 0.45 * y + 0.55 * ty, 0.45 * z + 0.55 * tz);
        const [qx, qy, qz, qw] = Q[j];
        joints[j].quaternion.set(qx, qy, qz, qw);
        const fwd = new THREE.Vector3(0, 0, shWidth * 0.25).applyQuaternion(joints[j].quaternion);
        visor.position.copy(joints[j].position).add(fwd);
        visor.quaternion.copy(joints[j].quaternion);
      } else {
        joints[j].position.set(x, y, z);
      }
    }

    for (const seg of limbs) {
      const { pa, ch, pName, cName, isTorso, isFinger, mesh } = seg;
      if (pName === "Head" || pName === "Hips" && (cName === "LeftUpLeg" || cName === "RightUpLeg")) {
        mesh.visible = false;
        continue;
      }
      vA.fromArray(P[pa]);
      vB.fromArray(P[ch]);
      dirV.subVectors(vB, vA);
      const len = dirV.length();
      if (len < 1e-4) {
        mesh.visible = false;
        continue;
      }
      mesh.visible = true;
      mesh.position.addVectors(vA, vB).multiplyScalar(0.5);
      if (isTorso) {
        const [qx, qy, qz, qw] = Q[pa];
        mesh.quaternion.set(qx, qy, qz, qw);
        const w = shWidth * (pName === "Spine2" ? 0.50 : 0.43);
        mesh.scale.set(w, len * 0.72, w * 0.55);
      } else {
        qTmp.setFromUnitVectors(upY, dirV.normalize());
        mesh.quaternion.copy(qTmp);
        const r = isFinger ? Math.max(len * 0.22, 0.005) : Math.max(len * (THICK[pName] || 0.16), 0.012);
        mesh.scale.set(r, len * 0.92, r);
      }
    }
  }
}

function animate(now) {
  requestAnimationFrame(animate);
  controls.update();
  if (motionData && playing) {
    const vid = $("overlayVideo");
    if (vid && !vid.paused && vid.duration > 0) {
      const f = Math.floor((vid.currentTime / vid.duration) * motionData.total_frames);
      setFrame(f);
    } else if (now - lastTime >= 1000 / motionData.fps) {
      lastTime = now;
      setFrame(curFrame + 1);
    }
  }
  renderer.render(scene, camera);
}
requestAnimationFrame(animate);

// --- Transport controls ------------------------------------------------------
$("playBtn").onclick = () => {
  playing = !playing;
  $("playBtn").textContent = playing ? "⏸ 暂停" : "▶ 播放";
  const vid = $("overlayVideo");
  if (vid.src) playing ? vid.play() : vid.pause();
};

$("frameSlider").oninput = (e) => {
  playing = false;
  $("playBtn").textContent = "▶ 播放";
  const f = Number(e.target.value);
  setFrame(f);
  const vid = $("overlayVideo");
  if (vid.src && motionData) vid.currentTime = (f / motionData.total_frames) * (vid.duration || 0);
};

// --- Job submission & result loading ----------------------------------------
async function loadJobResult(res) {
  const vid = $("overlayVideo");
  vid.src = res.overlay_mp4;
  vid.play().catch(() => {});

  motionData = await (await fetch(res.viewer_json)).json();
  $("frameSlider").max = Math.max(0, motionData.total_frames - 1);
  buildMannequins(motionData);
  setFrame(0);
  playing = true;
  $("playBtn").textContent = "⏸ 暂停";

  $("personLegend").innerHTML = motionData.persons
    .map((p) => `<span class="chip"><span class="dot" style="background:${p.color}"></span>${p.name} (${p.num_frames}帧)</span>`)
    .join("");

  const items = [];
  if (res.zip) items.push(`<a class="dl-btn zip" href="${res.zip}" download>📦 一键打包下载全部 (FBX + BVH + .blend) <span>⬇</span></a>`);
  if (res.blend) items.push(`<a class="dl-btn" href="${res.blend}" download>🟠 Blender 多人白模工程 (scene_all_persons.blend) <span>⬇</span></a>`);
  for (const fbx of res.fbx || []) {
    const name = fbx.split("/").pop();
    items.push(`<a class="dl-btn" href="${fbx}" download>🧍 3D白模+骨骼动画 (${name}) <span>FBX ⬇</span></a>`);
  }
  for (const bvh of res.bvh || []) {
    const name = bvh.split("/").pop();
    items.push(`<a class="dl-btn" href="${bvh}" download>🦴 通用骨骼动作捕捉 (${name}) <span>BVH ⬇</span></a>`);
  }
  $("downloadsList").innerHTML = items.join("");
}

$("runBtn").onclick = async () => {
  const file = $("videoInput").files[0];
  if (!file) return alert("请先选择一个视频文件！");
  $("runBtn").disabled = true;
  $("progWrap").style.display = "flex";
  $("progFill").style.width = "2%";
  $("progMsg").textContent = "正在上传视频...";

  const fd = new FormData();
  fd.append("video", file);
  fd.append("backend", $("backend").value);
  fd.append("max_persons", $("maxPersons").value);
  fd.append("smooth", $("smooth").value);
  fd.append("target_fps", $("targetFps").value);

  const { job_id } = await (await fetch("/api/jobs", { method: "POST", body: fd })).json();
  const timer = setInterval(async () => {
    const st = await (await fetch(`/api/jobs/${job_id}`)).json();
    $("progFill").style.width = `${Math.round((st.progress || 0) * 100)}%`;
    $("progMsg").textContent = st.message || "";
    if (st.status === "done") {
      clearInterval(timer);
      $("runBtn").disabled = false;
      await loadJobResult(st.result);
    } else if (st.status === "error") {
      clearInterval(timer);
      $("runBtn").disabled = false;
      alert("处理出错: " + st.message);
    }
  }, 800);
};
