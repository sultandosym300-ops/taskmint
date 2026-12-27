"use client";

import { useEffect, useRef, useState } from "react";
import * as T from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

function plate(width: number, height: number, cut: number, depth: number) {
  const w = width / 2,
    h = height / 2;
  const shape = new T.Shape();
  shape.moveTo(-w + cut, -h);
  shape.lineTo(w - cut, -h);
  shape.quadraticCurveTo(w, -h, w, -h + cut);
  shape.lineTo(w, h - cut);
  shape.quadraticCurveTo(w, h, w - cut, h);
  shape.lineTo(-w + cut, h);
  shape.quadraticCurveTo(-w, h, -w, h - cut);
  shape.lineTo(-w, -h + cut);
  shape.quadraticCurveTo(-w, -h, -w + cut, -h);
  shape.closePath();
  const geometry = new T.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: true,
    bevelSize: 0.045,
    bevelThickness: 0.04,
    bevelSegments: 8,
    curveSegments: 24,
    steps: 1,
  });
  geometry.rotateX(-Math.PI / 2);
  return geometry;
}

function batchStaticMeshes(group: T.Group) {
  const batches = new Map<string, T.Mesh<T.BufferGeometry, T.Material>[]>();
  for (const child of group.children) {
    if (!(child instanceof T.Mesh)) continue;
    const mesh = child as T.Mesh<T.BufferGeometry, T.Material>;
    const key = mesh.geometry.uuid + mesh.material.uuid;
    const batch = batches.get(key) ?? [];
    batch.push(mesh);
    batches.set(key, batch);
  }
  for (const meshes of batches.values()) {
    if (meshes.length < 2) continue;
    const first = meshes[0];
    const instances = new T.InstancedMesh(
      first.geometry,
      first.material,
      meshes.length,
    );
    meshes.forEach((mesh, index) => {
      mesh.updateMatrix();
      instances.setMatrixAt(index, mesh.matrix);
      group.remove(mesh);
    });
    instances.computeBoundingSphere();
    group.add(instances);
  }
}

export default function CoreView({
  amount,
  selected,
  assembled = false,
  onModule,
}: {
  amount: number;
  selected: number;
  assembled?: boolean;
  onModule?: (index: number) => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const view = useRef({ amount, selected, assembled, onModule });
  const [ready, setReady] = useState(false);

  useEffect(() => {
    view.current = { amount, selected, assembled, onModule };
  }, [amount, selected, assembled, onModule]);
  useEffect(() => {
    const element = host.current;
    if (!element) return;
    let renderer: T.WebGLRenderer;
    try {
      const canvas = element.ownerDocument.createElement("canvas");
      const settings = {
        alpha: true,
        antialias: true,
        preserveDrawingBuffer: location.search.includes("render=core"),
      };
      const context = canvas.getContext("webgl2", settings);
      if (!context || !(context instanceof WebGL2RenderingContext)) return;
      renderer = new T.WebGLRenderer({ canvas, context, ...settings });
    } catch {
      return;
    }
    renderer.setClearColor(0, 0);
    renderer.toneMapping = T.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.domElement.setAttribute("aria-hidden", "true");
    element.appendChild(renderer.domElement);

    const scene = new T.Scene(),
      camera = new T.PerspectiveCamera(34, 1, 0.1, 100);
    const environment = new RoomEnvironment();
    const pmrem = new T.PMREMGenerator(renderer);
    const reflections = pmrem.fromScene(environment, 0.05);
    scene.environment = reflections.texture;
    scene.environmentIntensity = 0.8;
    environment.dispose();
    pmrem.dispose();
    const root = new T.Group();
    scene.add(root);
    const ambient = new T.HemisphereLight(0xf1f6ff, 0x080d17, 1.25);
    scene.add(ambient);
    const key = new T.DirectionalLight(0xffffff, 2.7);
    key.position.set(3, 8, 5);
    scene.add(key);
    const rim = new T.DirectionalLight(0xdbeaff, 2.2);
    rim.position.set(-6, 3, -4);
    scene.add(rim);
    const side = new T.DirectionalLight(0x9cb9d0, 1.25);
    side.position.set(6, -3, 4);
    scene.add(side);

    const graphite = new T.MeshStandardMaterial({
      color: 0x313943,
      metalness: 0.67,
      roughness: 0.33,
    });
    const chrome = new T.MeshStandardMaterial({
      color: 0xcbd2db,
      metalness: 0.88,
      roughness: 0.22,
    });
    const dark = new T.MeshStandardMaterial({
      color: 0x0e131c,
      metalness: 0.38,
      roughness: 0.5,
    });
    const brass = new T.MeshStandardMaterial({
      color: 0x8796a7,
      metalness: 0.52,
      roughness: 0.36,
    });
    const track = new T.MeshBasicMaterial({
      color: 0x67a6ca,
      transparent: true,
      opacity: 0.66,
    });
    const light = new T.MeshBasicMaterial({ color: 0xe0f3ff });
    const pillar = new T.CylinderGeometry(0.043, 0.043, 1, 24);
    const bolt = new T.CylinderGeometry(0.058, 0.058, 0.045, 24);
    const boltSlot = new T.BoxGeometry(0.068, 0.006, 0.014);
    const terminal = new T.BoxGeometry(0.095, 0.045, 0.17);
    const nub = new T.BoxGeometry(0.29, 0.11, 0.29);
    const giant = new T.BoxGeometry(1.52, 0.13, 1.52);
    const glass = new T.MeshPhysicalMaterial({
      color: 0x153449,
      roughness: 0.12,
      metalness: 0.12,
      transparent: true,
      opacity: 0.82,
      depthWrite: false,
      ior: 1.45,
      clearcoat: 1,
      clearcoatRoughness: 0.1,
    });
    function add(
      group: T.Object3D,
      geometry: T.BufferGeometry,
      material: T.Material,
      x = 0,
      y = 0,
      z = 0,
    ) {
      const object = new T.Mesh(geometry, material);
      object.position.set(x, y, z);
      group.add(object);
      return object;
    }
    const colors = [0x303a47, 0x4d6072, 0x293747, 0x536474, 0x959eaa];
    const selectionMaterial = new T.LineBasicMaterial({ color: 0x81c4ff });
    const layers = colors.map((color, index) => {
      const group = new T.Group();
      group.userData.module = index;
      root.add(group);
      const size = [4.06, 4.0, 3.89, 3.82, 3.74][index];
      const depth = [0.25, 0.13, 0.2, 0.15, 0.24][index];
      const face = new T.MeshStandardMaterial({
        color,
        metalness: index === 4 ? 0.82 : 0.68,
        roughness: 0.26,
        emissive: 0x153654,
        emissiveIntensity: 0.1,
      });
      const bodyGeometry = plate(size, size, 0.42, depth);
      add(group, bodyGeometry, face);
      const outline = bodyGeometry.parameters.shapes as T.Shape;
      const outlinePoints = outline
        .getPoints(12)
        .map((point) => new T.Vector3(point.x, depth + 0.055, -point.y));
      const selection = new T.LineLoop(
        new T.BufferGeometry().setFromPoints(outlinePoints),
        selectionMaterial,
      );
      selection.visible = false;
      group.add(selection);
      add(
        group,
        plate(size - 0.105, size - 0.105, 0.4, 0.05),
        index === 4 ? chrome : graphite,
        0,
        -0.085,
      );
      add(
        group,
        plate(size - 0.24, size - 0.24, 0.37, 0.027),
        index === 4 ? dark : graphite,
        0,
        depth + 0.006,
      );
      const s = size / 2 - 0.28;
      for (const x of [-s, s])
        for (const z of [-s, s]) {
          add(group, bolt, chrome, x, depth + 0.055, z);
          const slot = add(group, boltSlot, dark, x, depth + 0.08, z);
          slot.rotation.y = 0.5 + index * 0.3;
        }
      for (let j = 0; j < 18; j++) {
        add(
          group,
          terminal,
          j % 6 === 0 ? light : brass,
          (j - 8.5) * 0.17,
          0.065,
          size / 2 - 0.028,
        );
        add(
          group,
          terminal,
          j % 6 === 0 ? track : brass,
          (j - 8.5) * 0.17,
          0.065,
          -size / 2 + 0.028,
        );
      }
      if (index === 4) {
        add(group, plate(2.63, 2.63, 0.34, 0.105), chrome, 0, depth + 0.055);
        add(group, plate(2.49, 2.49, 0.31, 0.115), glass, 0, depth + 0.092);
        add(group, plate(2.03, 2.03, 0.27, 0.033), track, 0, depth + 0.215);
        add(group, plate(1.95, 1.95, 0.26, 0.033), dark, 0, depth + 0.224);
        for (let i = 0; i < 3; i++) {
          const bar = add(
            group,
            new T.BoxGeometry(0.137, 0.022, 1.04),
            i === 1 ? light : chrome,
            (i - 1) * 0.3,
            depth + 0.335,
            0,
          );
          bar.rotation.y = -0.68;
        }
        for (let j = 0; j < 9; j++) {
          add(
            group,
            new T.BoxGeometry(0.033, 0.009, 0.195),
            j < 3 ? light : track,
            (j - 4) * 0.106,
            depth + 0.058,
            1.49,
          );
        }
      } else {
        add(group, giant, index % 2 ? glass : dark, 0, depth + 0.04, 0);
        for (let a = 0; a < 6; a++) {
          const position = (a - 2.5) * 0.29;
          add(
            group,
            nub,
            a % 3 === 0 ? light : chrome,
            -1.24,
            depth + 0.06,
            position,
          );
          add(
            group,
            nub,
            a % 3 === 1 ? track : dark,
            1.24,
            depth + 0.06,
            position,
          );
          const runs = new T.BufferGeometry().setFromPoints([
            new T.Vector3(-1.55, depth + 0.097, position),
            new T.Vector3(-0.98, depth + 0.097, position),
            new T.Vector3(-0.73, depth + 0.097, position + 0.15),
            new T.Vector3(0.74, depth + 0.097, position + 0.15),
            new T.Vector3(0.98, depth + 0.097, position),
            new T.Vector3(1.52, depth + 0.097, position),
          ]);
          group.add(new T.Line(runs, track));
        }
      }
      batchStaticMeshes(group);
      return { group, face, selection };
    });
    const streams = new T.Group();
    root.add(streams);
    for (const x of [-1.23, 0, 1.23])
      for (const z of [-1.54, 1.54]) {
        add(
          streams,
          pillar,
          new T.MeshBasicMaterial({
            color: 0xb3e6ff,
            transparent: true,
            opacity: 0.21,
          }),
          x,
          0,
          z,
        );
      }
    const particles = Array.from({ length: 14 }, (_, i) =>
      add(
        streams,
        new T.SphereGeometry(0.024, 6, 4),
        light,
        ((i % 3) - 1) * 1.23,
        0,
        i % 2 === 0 ? 1.54 : -1.54,
      ),
    );
    const ray = new T.Raycaster(),
      mouse = new T.Vector2();
    let vx = 0,
      vy = 0;
    const pointer = (event: PointerEvent) => {
      if (event.pointerType === "touch") return;
      const box = element.getBoundingClientRect();
      vx = ((event.clientX - box.left) / box.width - 0.5) * 2;
      vy = ((event.clientY - box.top) / box.height - 0.5) * 2;
    };
    const leave = () => {
      vx = 0;
      vy = 0;
    };
    const click = (event: MouseEvent) => {
      if (!view.current.onModule) return;
      const rect = element.getBoundingClientRect();
      mouse.set(
        ((event.clientX - rect.left) / rect.width) * 2 - 1,
        -((event.clientY - rect.top) / rect.height) * 2 + 1,
      );
      ray.setFromCamera(mouse, camera);
      const hit = ray.intersectObjects(
        layers.map((item) => item.group),
        true,
      )[0];
      let item = hit?.object;
      while (item && item.userData.module === undefined)
        item = item.parent as typeof item;
      if (item) view.current.onModule(item.userData.module);
    };
    element.addEventListener("pointermove", pointer);
    element.addEventListener("pointerleave", leave);
    element.addEventListener("click", click);
    const resize = () => {
      force = true;
      const width = Math.max(1, element.clientWidth);
      const height = Math.max(1, element.clientHeight);
      const bounds = element.getBoundingClientRect();
      // Include the existing CSS enlargement: otherwise a sharp framebuffer
      // becomes visibly soft when the hero scales it up on a Retina display.
      const scale = Math.max(1, bounds.width / width, bounds.height / height);
      const ratio = Math.min(
        (window.devicePixelRatio || 1) * scale,
        3,
        Math.sqrt(8_000_000 / (width * height)),
      );
      renderer.setPixelRatio(ratio);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height, false);
    };
    let animation = 0,
      progress = 0,
      rotX = 0,
      rotY = -0.25,
      last = performance.now(),
      force = true;
    const observer = new ResizeObserver(resize);
    observer.observe(element);
    window.addEventListener("resize", resize);
    resize();
    function frame(time: number) {
      if (time - last < 1000 / 30) {
        animation = requestAnimationFrame(frame);
        return;
      }
      const state = view.current;
      const dt = Math.max(0, (time - last) / 1000);
      last = time;
      const smooth = 1 - Math.exp(-dt * 6.5);
      const dirty =
        force ||
        progress > 0.36 ||
        Math.abs(state.amount - progress) > 0.0002 ||
        Math.abs(vy * 0.12 - rotX) > 0.0002 ||
        Math.abs(
          -0.25 +
            vx * 0.28 +
            Math.sin(time * 0.00023) * 0.1 +
            progress * 0.13 -
            rotY,
        ) > 0.0002;
      animation = requestAnimationFrame(frame);
      if (!dirty) return;
      force = false;
      progress += (state.amount - progress) * smooth;
      rotX += (vy * 0.12 - rotX) * smooth;
      rotY +=
        (-0.25 +
          vx * 0.28 +
          Math.sin(time * 0.00023) * 0.1 +
          progress * 0.13 -
          rotY) *
        smooth;
      root.rotation.set(rotX, rotY, 0);
      key.position.x = 3 + vx * 2;
      const distance = 1 + Math.max(0, 1.15 - camera.aspect) * 0.36;
      const cameraDistance =
        distance * (1 - 0.1 * Math.sin(progress * Math.PI) + progress * 0.16);
      camera.position.set(
        6.5 * cameraDistance,
        (6.5 - progress * 2.3) * cameraDistance,
        (8.7 + progress * 0.8) * cameraDistance,
      );
      camera.lookAt(0, 0, 0);
      const factor = state.assembled ? 0 : progress;
      layers.forEach(({ group, face, selection }, index) => {
        const active = index === state.selected && factor > 0.12;
        selection.visible = active;
        group.position.y = (index - 2) * (0.285 + factor * 1.45);
        group.position.z +=
          ((active ? factor * 0.28 : 0) - group.position.z) * smooth;
        group.position.x = (index - 2) * factor * 0.18;
        group.rotation.y = (index - 2) * factor * 0.075;
        face.emissiveIntensity +=
          ((active ? 0.95 : 0.08) - face.emissiveIntensity) * smooth;
      });
      streams.visible = factor > 0.4;
      streams.children.slice(0, 6).forEach((mesh) => {
        mesh.scale.y = 4 * (0.285 + factor * 1.45);
      });
      particles.forEach((particle, index) => {
        particle.position.y =
          (((time * 0.00022 + index * 0.137) % 1) - 0.5) *
          (4 * (0.285 + factor * 1.45));
      });
      renderer.render(scene, camera);
    }
    const lost = (event: Event) => {
      event.preventDefault();
      cancelAnimationFrame(animation);
      setReady(false);
    };
    renderer.domElement.addEventListener("webglcontextlost", lost);
    animation = requestAnimationFrame(frame);
    setReady(true);
    return () => {
      setReady(false);
      cancelAnimationFrame(animation);
      observer.disconnect();
      window.removeEventListener("resize", resize);
      element.removeEventListener("pointermove", pointer);
      element.removeEventListener("pointerleave", leave);
      element.removeEventListener("click", click);
      renderer.domElement.removeEventListener("webglcontextlost", lost);
      const resources = new Set<T.BufferGeometry | T.Material>();
      scene.traverse((object) => {
        if (object instanceof T.InstancedMesh) object.dispose();
        if (object instanceof T.Mesh || object instanceof T.Line) {
          resources.add(object.geometry);
          for (const material of [object.material].flat())
            resources.add(material);
        }
      });
      resources.forEach((resource) => resource.dispose());
      reflections.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, []);
  return (
    <div
      ref={host}
      className={"core-canvas" + (ready ? " ready" : "")}
      aria-hidden="true"
    />
  );
}
