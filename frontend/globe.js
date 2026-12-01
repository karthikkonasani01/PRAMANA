// PRAMANA globe: a textured Earth (NASA Blue Marble), a starfield and an atmosphere glow, rendered behind the
// page. Pages move it with setLayout(); the check page flies it to a state with focus(lat, lon, outline).
import * as THREE from "./vendor/three.module.min.js";

const DEG = Math.PI / 180;
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

export function createGlobe(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 200);
  camera.position.set(0, 0, 4.2);

  // stars
  const starGeo = new THREE.BufferGeometry();
  const N = 1800, pos = new Float32Array(N * 3), size = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const u = Math.random() * 2 - 1, t = Math.random() * Math.PI * 2, r = 60 + Math.random() * 30;
    const s = Math.sqrt(1 - u * u);
    pos.set([r * s * Math.cos(t), r * u, r * s * Math.sin(t)], i * 3);
    size[i] = Math.random() < 0.06 ? 2.2 : 1.1;
  }
  starGeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  starGeo.setAttribute("size", new THREE.BufferAttribute(size, 1));
  const stars = new THREE.Points(starGeo, new THREE.PointsMaterial({ color: 0xc9d4ff, size: 0.18, sizeAttenuation: true,
    transparent: true, opacity: 0.75, depthWrite: false }));
  scene.add(stars);

  // earth
  const earth = new THREE.Group();
  scene.add(earth);
  const loader = new THREE.TextureLoader();
  const map = loader.load("/app/img/earth.jpg");
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  const bump = loader.load("/app/img/earth-bump.png");
  const globeMat = new THREE.MeshPhongMaterial({ map, bumpMap: bump, bumpScale: 0.02, specular: new THREE.Color(0x1d2a44),
    shininess: 12 });
  const globe = new THREE.Mesh(new THREE.SphereGeometry(1, 96, 96), globeMat);
  earth.add(globe);

  // atmosphere (fresnel glow)
  const atmo = new THREE.Mesh(new THREE.SphereGeometry(1.12, 96, 96), new THREE.ShaderMaterial({
    side: THREE.BackSide, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: "varying vec3 vN; void main(){ vN = normalize(normalMatrix * normal); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }",
    fragmentShader: "varying vec3 vN; void main(){ float i = pow(0.72 - dot(vN, vec3(0.0,0.0,1.0)), 3.2); gl_FragColor = vec4(0.35,0.6,1.0,1.0) * i; }",
  }));
  scene.add(atmo);

  scene.add(new THREE.AmbientLight(0xffffff, 0.55));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(-3, 1.5, 3);
  scene.add(sun);

  // outline + marker layer (child of the earth so they rotate with it)
  const overlay = new THREE.Group();
  earth.add(overlay);

  // ------------------------------------------------------------------ state
  const cur = { x: 0, y: 0, scale: 1, dist: 4.2, rx: 0.35, ry: -1.4, dim: 0 };
  const tgt = { ...cur };
  let spin = !reduced, focused = false;

  function resize() {
    const w = window.innerWidth, h = window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener("resize", resize);
  resize();

  function lonLatToVec(lon, lat, r = 1.0) {
    const phi = (lon + 180) * DEG, theta = (90 - lat) * DEG;
    return new THREE.Vector3(-r * Math.sin(theta) * Math.cos(phi), r * Math.cos(theta), r * Math.sin(theta) * Math.sin(phi));
  }

  function clearOverlay() { while (overlay.children.length) overlay.remove(overlay.children[0]); }

  function drawOutline(rings, color = 0xe5534b) {
    for (const ring of rings) {
      const pts = ring.map(([lon, lat]) => lonLatToVec(lon, lat, 1.003));
      const line = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95 }));
      overlay.add(line);
      // translucent fill: triangulate the ring in lon/lat, then lift the triangles onto the sphere
      const contour = ring.map(([lon, lat]) => new THREE.Vector2(lon, lat));
      const faces = THREE.ShapeUtils.triangulateShape(contour, []);
      const verts = [];
      for (const f of faces) for (const i of f) { const v = lonLatToVec(ring[i][0], ring[i][1], 1.0025); verts.push(v.x, v.y, v.z); }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
      overlay.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.25,
        side: THREE.DoubleSide, depthWrite: false })));
    }
  }

  function drawMarker(lon, lat) {
    const p = lonLatToVec(lon, lat, 1.01);
    const dot = new THREE.Mesh(new THREE.SphereGeometry(0.0045, 16, 16), new THREE.MeshBasicMaterial({ color: 0xf3c66b }));
    dot.position.copy(p);
    overlay.add(dot);
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.008, 0.0105, 48), new THREE.MeshBasicMaterial({ color: 0xf3c66b,
      transparent: true, opacity: 0.9, side: THREE.DoubleSide }));
    ring.position.copy(p);
    ring.lookAt(p.clone().multiplyScalar(2));
    ring.userData.pulse = true;
    overlay.add(ring);
  }

  // ------------------------------------------------------------------ public API
  const api = {
    /** x, y in screen fractions (-0.5..0.5), scale = globe size factor */
    setLayout({ x = 0, y = 0, scale = 1, dim = 0 } = {}) { Object.assign(tgt, { x, y, scale, dim }); },
    /** rotate to a place; zoom > 1 brings the camera closer */
    focus(lat, lon, { zoom = 1, rings = null, marker = true } = {}) {
      clearOverlay();
      if (rings) drawOutline(rings);
      if (marker) drawMarker(lon, lat);
      const phi = (lon + 180) * DEG;
      let ry = Math.PI / 2 - phi;
      // shortest way round
      while (ry - cur.ry > Math.PI) ry -= 2 * Math.PI;
      while (ry - cur.ry < -Math.PI) ry += 2 * Math.PI;
      tgt.ry = ry; tgt.rx = lat * DEG; tgt.dist = 4.2 / zoom;
      focused = true; spin = false;
    },
    release() { clearOverlay(); focused = false; spin = !reduced; tgt.dist = 4.2; tgt.rx = 0.35; },
    lookAtIndia() { api.focus(22, 80, { zoom: 1, marker: false }); focused = false; },
  };

  // ------------------------------------------------------------------ loop
  const clock = new THREE.Clock();
  let last = 0;
  function frame(now) {
    requestAnimationFrame(frame);
    if (document.hidden || now - last < 33) return;      // at most ~30 frames per second
    last = now;
    const dt = Math.min(clock.getDelta(), 0.1);
    const k = 1 - Math.pow(0.0025, dt);          // smooth approach, frame-rate independent
    for (const key of ["x", "y", "scale", "dist", "rx", "dim"]) cur[key] += (tgt[key] - cur[key]) * k;
    if (spin && !focused) { tgt.ry += dt * 0.05; }
    cur.ry += (tgt.ry - cur.ry) * k;
    earth.rotation.set(cur.rx, cur.ry, 0, "XYZ");
    const vh = 2 * Math.tan((camera.fov * DEG) / 2) * cur.dist, vw = vh * camera.aspect;
    earth.position.set(cur.x * vw, cur.y * vh, 0);
    earth.scale.setScalar(cur.scale);
    atmo.position.copy(earth.position);
    atmo.scale.setScalar(cur.scale);
    camera.position.z = cur.dist;
    stars.rotation.y += dt * 0.004;
    globeMat.color.setScalar(1 - 0.75 * cur.dim);
    atmo.visible = cur.dim < 0.6;
    const t = clock.elapsedTime;
    overlay.children.forEach(o => { if (o.userData.pulse) o.scale.setScalar(1 + 0.6 * ((t * 0.8) % 1)); });
    renderer.render(scene, camera);
  }
  requestAnimationFrame(frame);
  return api;
}
