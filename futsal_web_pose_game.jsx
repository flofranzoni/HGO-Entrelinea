/*
Futsal Web - Juego con cámara (estilo realista) - Personajes de fútbol
Archivo: FutsalWeb_PoseGame.jsx

Mejoras tras debug:
- Añadí comprobaciones robustas para la webcam antes de llamar al detector (evita errores si la cámara no entregó frames aún).
- La carga del backend de TF espera `tf.ready()` para asegurar que WebGL esté inicializado.
- `startGame` ahora espera a que la cámara tenga frames disponibles antes de lanzar el loop.
- Manejo de errores más explícito y mensajes en pantalla.
- Protección al cancelar `requestAnimationFrame`.

Instalación (recomendado con Vite o Create React App):

npm init vite@latest mygame -- --template react
cd mygame
npm install
npm install @tensorflow/tfjs-backend-webgl @tensorflow-models/pose-detection react-webcam

# luego pegar este archivo en src/components/FutsalWeb_PoseGame.jsx y usarlo en App.jsx

Notas:
- Pedirá permiso de cámara en el navegador.
- Para producción / mejor rendimiento, servir por HTTPS (navigator.mediaDevices requiere origen seguro en algunos navegadores).
- Si querés cambiar los sprites de jugadores/defensores, reemplazá los rects por imágenes.
*/

import React, { useRef, useEffect, useState } from "react";
import Webcam from "react-webcam";

export default function FutsalWebPoseGame() {
  const webcamRef = useRef(null);
  const canvasRef = useRef(null);
  const [modelLoaded, setModelLoaded] = useState(false);
  const detectorRef = useRef(null);
  const rafRef = useRef(null);
  const cancelRequestedRef = useRef(false);

  // Game state
  const [running, setRunning] = useState(false);
  const [score, setScore] = useState(0);
  const [gameOver, setGameOver] = useState(false);
  const [playerLane, setPlayerLane] = useState(1); // 0-left,1-mid,2-right
  const [statusMessage, setStatusMessage] = useState('');

  // defenders state
  const defendersRef = useRef([]);
  const spawnTimerRef = useRef(0);

  // settings
  const WIDTH = 900;
  const HEIGHT = 540;
  const LANE_X = [WIDTH * 0.22, WIDTH * 0.5, WIDTH * 0.78];
  const PLAYER_Y = HEIGHT * 0.82;

  useEffect(() => {
    let isMounted = true;
    async function loadDetector() {
      try {
        setStatusMessage('Inicializando TensorFlow...');
        const tf = await import('@tensorflow/tfjs-backend-webgl');
        // force backend
        await tf.setBackend('webgl');
        await tf.ready();

        setStatusMessage('Cargando modelo de pose...');
        const posed = await import('@tensorflow-models/pose-detection');
        // create detector using MoveNet
        const detector = await posed.createDetector(posed.SupportedModels.MoveNet, {
          modelType: posed.movenet.modelType.SINGLEPOSE_LIGHTNING
        });

        detectorRef.current = detector;
        if (isMounted) {
          setModelLoaded(true);
          setStatusMessage('Detector listo');
        }
      } catch (e) {
        console.error('Error cargando detector de pose:', e);
        setStatusMessage('Error cargando detector. Revisá la consola.');
      }
    }
    loadDetector();

    return () => { isMounted = false; };
  }, []);

  useEffect(() => {
    // Stop animation frame when not running
    if (!running) {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
      return;
    }

    // initialize state
    defendersRef.current = [];
    spawnTimerRef.current = 0;
    setScore(0);
    setGameOver(false);
    cancelRequestedRef.current = false;

    const ctx = canvasRef.current && canvasRef.current.getContext ? canvasRef.current.getContext('2d') : null;

    let lastTime = performance.now();

    const loop = async (now) => {
      if (cancelRequestedRef.current) return;
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;

      // Update pose
      await updatePoseAndPlayerLane();
      // Update defenders using dt approximation
      updateDefenders(dt);
      // Draw everything
      if (ctx) draw(ctx);
      // Check collisions
      checkCollisions();

      rafRef.current = requestAnimationFrame(loop);
    };

    rafRef.current = requestAnimationFrame(loop);

    return () => {
      cancelRequestedRef.current = true;
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    };
  }, [running]);

  // Utility: wait for video to have frames (non-blocking with timeout)
  function waitForVideoReady(timeoutMs = 3000) {
    return new Promise((resolve) => {
      const video = webcamRef.current && webcamRef.current.video;
      if (!video) return resolve(false);

      if (video.readyState >= 2) return resolve(true); // HAVE_CURRENT_DATA

      let elapsed = 0;
      const interval = 100;
      const iv = setInterval(() => {
        elapsed += interval;
        if (video.readyState >= 2) {
          clearInterval(iv);
          resolve(true);
        } else if (elapsed >= timeoutMs) {
          clearInterval(iv);
          resolve(false);
        }
      }, interval);
    });
  }

  async function updatePoseAndPlayerLane() {
    try {
      if (!detectorRef.current) return;
      const video = webcamRef.current && webcamRef.current.video;
      if (!video) return;

      // If video not ready, skip frame silently
      if (video.readyState < 2) return;

      // estimate poses
      const poses = await detectorRef.current.estimatePoses(video, { maxPoses: 1, flipHorizontal: true });

      if (poses && poses.length > 0 && poses[0].keypoints) {
        const keypoints = poses[0].keypoints;

        // seleccionar hips o shoulders
        const leftHip = keypoints.find(k => (k.name === 'left_hip' || k.part === 'left_hip'));
        const rightHip = keypoints.find(k => (k.name === 'right_hip' || k.part === 'right_hip'));
        const leftShoulder = keypoints.find(k => (k.name === 'left_shoulder' || k.part === 'left_shoulder'));
        const rightShoulder = keypoints.find(k => (k.name === 'right_shoulder' || k.part === 'right_shoulder'));

        let x = null;
        if (leftHip && rightHip && Number.isFinite(leftHip.x) && Number.isFinite(rightHip.x)) {
          x = (leftHip.x + rightHip.x) / 2;
        } else if (leftShoulder && rightShoulder && Number.isFinite(leftShoulder.x) && Number.isFinite(rightShoulder.x)) {
          x = (leftShoulder.x + rightShoulder.x) / 2;
        }

        if (x !== null) {
          const vw = video.videoWidth || webcamRef.current.video.width;
          if (!vw || vw === 0) return;
          const norm = x / vw;
          const lane = norm < 0.33 ? 0 : (norm < 0.66 ? 1 : 2);
          // only update if changed to avoid re-renders too frecuentes
          setPlayerLane(prev => (prev === lane ? prev : lane));
        }
      }
    } catch (e) {
      // Log and continue. Evita romper el loop por errores puntuales.
      console.warn('updatePoseAndPlayerLane error:', e);
    }
  }

  function updateDefenders(dt = 1/60) {
    const list = defendersRef.current;
    // spawn
    spawnTimerRef.current += dt;
    const spawnInterval = Math.max(0.6, 1.6 - Math.min(1.0, score / 10));
    if (spawnTimerRef.current >= spawnInterval) {
      spawnTimerRef.current = 0;
      const lane = Math.floor(Math.random() * 3);
      list.push({ lane, y: -80, speed: 120 + Math.random() * 80 });
    }

    // update positions
    for (let d of list) d.y += d.speed * dt;
    // remove offscreen and reward
    for (let i = list.length - 1; i >= 0; i--) {
      if (list[i].y > HEIGHT + 100) {
        list.splice(i, 1);
        setScore(s => s + 1);
      }
    }
  }

  function checkCollisions() {
    const list = defendersRef.current;
    for (let d of list) {
      const lane = d.lane;
      const dx = Math.abs(LANE_X[lane] - LANE_X[playerLane]);
      const dy = Math.abs(d.y - PLAYER_Y);
      if (dx < 80 && dy < 60) {
        setGameOver(true);
        setRunning(false);
        break;
      }
    }
  }

  function draw(ctx) {
    // clear
    ctx.clearRect(0, 0, WIDTH, HEIGHT);

    // draw background (realistic futsal-like)
    ctx.fillStyle = '#2b6e4d';
    ctx.fillRect(0, 0, WIDTH, HEIGHT);

    // court lines
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(40, 40);
    ctx.lineTo(WIDTH - 40, 40);
    ctx.lineTo(WIDTH - 40, HEIGHT - 40);
    ctx.lineTo(40, HEIGHT - 40);
    ctx.closePath();
    ctx.stroke();

    // center line
    ctx.beginPath();
    ctx.moveTo(WIDTH / 2, 40);
    ctx.lineTo(WIDTH / 2, HEIGHT - 40);
    ctx.stroke();

    // draw lanes
    for (let i = 0; i < 3; i++) {
      ctx.beginPath();
      ctx.moveTo(LANE_X[i], 40);
      ctx.lineTo(LANE_X[i], HEIGHT - 40);
      ctx.strokeStyle = 'rgba(255,255,255,0.15)';
      ctx.lineWidth = 6;
      ctx.stroke();
    }

    // draw defenders
    for (let d of defendersRef.current) {
      const x = LANE_X[d.lane];
      const y = d.y;
      ctx.fillStyle = '#1f2937';
      ctx.beginPath();
      ctx.ellipse(x, y - 10, 28, 40, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#f7c59f';
      ctx.beginPath();
      ctx.arc(x, y - 55, 14, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#ef4444';
      ctx.fillRect(x - 22, y - 10, 44, 10);
    }

    // draw player
    const px = LANE_X[playerLane];
    const py = PLAYER_Y;
    ctx.fillStyle = '#111827';
    ctx.fillRect(px - 12, py - 10, 10, 30);
    ctx.fillRect(px + 2, py - 10, 10, 30);
    ctx.fillStyle = '#0ea5a4';
    ctx.fillRect(px - 20, py - 50, 40, 40);
    ctx.fillStyle = '#f7c59f';
    ctx.beginPath();
    ctx.arc(px, py - 70, 16, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(px, py + 10, 12, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#000000';
    ctx.lineWidth = 1;
    ctx.stroke();

    // HUD
    ctx.fillStyle = '#ffffff';
    ctx.font = '28px Inter, Arial';
    ctx.fillText(`Puntuación: ${score}`, 20, 36);

    if (!modelLoaded) {
      ctx.fillStyle = 'rgba(0,0,0,0.6)';
      ctx.fillRect(WIDTH - 260, 10, 240, 40);
      ctx.fillStyle = '#fff';
      ctx.font = '16px Inter, Arial';
      ctx.fillText(statusMessage || 'Cargando detector de pose...', WIDTH - 250, 36);
    }

    if (gameOver) {
      ctx.fillStyle = 'rgba(0,0,0,0.6)';
      ctx.fillRect(WIDTH / 2 - 180, HEIGHT / 2 - 60, 360, 120);
      ctx.fillStyle = '#fff';
      ctx.font = '36px Inter, Arial';
      ctx.fillText('GAME OVER', WIDTH / 2 - 110, HEIGHT / 2 - 10);
      ctx.font = '20px Inter, Arial';
      ctx.fillText(`Puntuación final: ${score}`, WIDTH / 2 - 90, HEIGHT / 2 + 30);
    }
  }

  async function startGame() {
    if (!modelLoaded) {
      setStatusMessage('El detector aún no está listo. Esperá...');
      return;
    }

    setStatusMessage('Verificando cámara...');
    const ok = await waitForVideoReady(3000);
    if (!ok) {
      setStatusMessage('No se detecta la cámara o no entrega frames. Revisá permisos y la conexión.');
      return;
    }

    setStatusMessage('Iniciando juego');
    setRunning(true);
  }

  function stopGame() {
    setRunning(false);
    setStatusMessage('Juego parado');
  }

  return (
    <div className="min-h-screen flex items-center justify-center bg-slate-800 p-4">
      <div className="max-w-5xl w-full grid grid-cols-12 gap-4">
        <div className="col-span-8 bg-white rounded-2xl shadow-lg p-2">
          <div className="relative">
            <canvas ref={canvasRef} width={WIDTH} height={HEIGHT} className="w-full h-auto rounded-lg" />
            <div className="absolute top-4 left-4 bg-black bg-opacity-40 text-white px-3 py-1 rounded">
              {modelLoaded ? 'Detector listo' : statusMessage || 'Cargando...'}
            </div>
          </div>
        </div>

        <div className="col-span-4 bg-white rounded-2xl shadow-lg p-4 flex flex-col gap-4">
          <h2 className="text-2xl font-bold">Futsal: Esquiva a los defensores</h2>
          <p className="text-sm text-gray-600">Estilo realista. Detecta lateralidad del jugador y mappea a 3 carriles. Ideal para nenes con pelota.</p>

          <div className="flex flex-col gap-2">
            <label className="text-sm font-medium">Cámara</label>
            <div className="bg-gray-100 rounded p-2">
              <Webcam
                audio={false}
                ref={webcamRef}
                mirrored={true}
                style={{ width: '100%', borderRadius: 8 }}
                videoConstraints={{ width: 640, height: 480, facingMode: 'user' }}
              />
            </div>
          </div>

          <div className="flex gap-2">
            <button
              className="flex-1 bg-green-600 text-white py-2 rounded hover:bg-green-700"
              onClick={startGame}
              disabled={!modelLoaded || running}
            >
              Iniciar
            </button>
            <button className="flex-1 bg-red-600 text-white py-2 rounded hover:bg-red-700" onClick={stopGame} disabled={!running}>Parar</button>
          </div>

          <div className="mt-2">
            <p className="font-medium">Puntuación: <span className="text-lg">{score}</span></p>
            <p className="text-sm text-gray-500 mt-1">Mueve tu cuerpo (sosteniendo la pelota) a izquierda/centro/derecha frente a la cámara para esquivar defensores.</p>
          </div>

          <div className="mt-auto text-xs text-gray-500">
            Permisos: concedé acceso a la cámara. Probar en sala con buena luz. Para mejor detección, situar la cámara a la altura media del cuerpo y a ~2-3 metros.
          </div>
        </div>
      </div>
    </div>
  );
}
