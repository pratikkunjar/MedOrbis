/**
 * MedOrbis 3D Orbit Scene & Motion Controller
 * Lazy-loads self-hosted Three.js (r149) and GSAP (3.12.5) when needed.
 * Respects prefers-reduced-motion, caps DPR/FPS, and pauses off-screen.
 */
(function (global) {
    'use strict';

    var THREE_URL = 'vendor/three.min.js';
    var GSAP_URL = 'vendor/gsap.min.js';

    var scriptPromises = {};
    var orbitState = {
        mounted: false,
        running: false,
        inView: true,
        rafId: 0,
        cleanup: null
    };

    function prefersReducedMotion() {
        try {
            return !!(global.matchMedia && global.matchMedia('(prefers-reduced-motion: reduce)').matches);
        } catch (_) {
            return false;
        }
    }

    function loadScriptOnce(src, globalName) {
        if (typeof document === 'undefined') return Promise.resolve(null);
        if (global[globalName]) return Promise.resolve(global[globalName]);
        if (scriptPromises[src]) return scriptPromises[src];

        scriptPromises[src] = new Promise(function (resolve, reject) {
            var s = document.createElement('script');
            s.src = src;
            s.async = true;
            s.onload = function () {
                if (global[globalName]) {
                    resolve(global[globalName]);
                } else {
                    reject(new Error(globalName + ' did not initialize'));
                }
            };
            s.onerror = function () {
                reject(new Error('Failed to load ' + src));
            };
            document.head.appendChild(s);
        });
        return scriptPromises[src];
    }

    function renderStaticFallback(container) {
        if (!container) return;
        if (container.querySelector('.orbit-static-svg')) return;
        container.innerHTML =
            '<svg class="orbit-static-svg" viewBox="0 0 360 360" fill="none" aria-hidden="true">' +
            '<circle cx="180" cy="180" r="132" stroke="rgba(79,193,179,0.22)" stroke-width="1"/>' +
            '<ellipse cx="180" cy="180" rx="138" ry="62" transform="rotate(-18 180 180)" stroke="rgba(143,163,173,0.25)" stroke-width="1"/>' +
            '<ellipse cx="180" cy="180" rx="126" ry="54" transform="rotate(24 180 180)" stroke="rgba(143,163,173,0.2)" stroke-width="1"/>' +
            '<circle cx="180" cy="180" r="24" fill="#101D28" stroke="#4FC1B3" stroke-width="1.5"/>' +
            '<circle cx="180" cy="180" r="5" fill="#4FC1B3"/>' +
            '<circle cx="180" cy="48" r="7" fill="#4FC1B3"/>' +
            '<circle cx="305" cy="145" r="7" fill="#D9B97A"/>' +
            '<circle cx="180" cy="312" r="7" fill="#A99BD8"/>' +
            '<circle cx="58" cy="215" r="7" fill="#D98B7A"/>' +
            '</svg>';
    }

    function initOrbitScene(container) {
        if (!container || orbitState.mounted || typeof document === 'undefined') return;
        orbitState.mounted = true;

        var reduced = prefersReducedMotion();

        loadScriptOnce(THREE_URL, 'THREE').then(function (THREE) {
            if (!container || !document.body.contains(container)) return;

            var renderer;
            try {
                renderer = new THREE.WebGLRenderer({
                    antialias: true,
                    alpha: true,
                    powerPreference: 'low-power'
                });
            } catch (_) {
                renderStaticFallback(container);
                return;
            }

            var width = container.clientWidth || 380;
            var height = container.clientHeight || 380;
            renderer.setPixelRatio(Math.min(global.devicePixelRatio || 1, 2));
            renderer.setSize(width, height, false);
            renderer.domElement.className = 'orbit-webgl-canvas';
            renderer.domElement.setAttribute('aria-hidden', 'true');
            container.innerHTML = '';
            container.appendChild(renderer.domElement);

            var scene = new THREE.Scene();
            var camera = new THREE.PerspectiveCamera(34, width / height, 0.1, 100);
            camera.position.set(0, 0.65, 9.2);
            camera.lookAt(0, 0, 0);

            var ambientLight = new THREE.AmbientLight(0xd9e8ec, 0.72);
            scene.add(ambientLight);

            var keyLight = new THREE.DirectionalLight(0x88ded3, 0.95);
            keyLight.position.set(4, 5, 6);
            scene.add(keyLight);

            var rimLight = new THREE.DirectionalLight(0x4fc1b3, 0.45);
            rimLight.position.set(-5, -3, -4);
            scene.add(rimLight);

            var root = new THREE.Group();
            scene.add(root);

            // Central matte clinical disc/sphere
            var coreGeo = new THREE.SphereGeometry(0.76, 36, 36);
            var coreMat = new THREE.MeshStandardMaterial({
                color: 0x132431,
                roughness: 0.68,
                metalness: 0.14
            });
            var coreMesh = new THREE.Mesh(coreGeo, coreMat);
            root.add(coreMesh);

            // Thin core meridian ring
            var coreRingGeo = new THREE.TorusGeometry(0.98, 0.012, 12, 72);
            var coreRingMat = new THREE.MeshBasicMaterial({
                color: 0x4fc1b3,
                transparent: true,
                opacity: 0.55
            });
            var coreRing = new THREE.Mesh(coreRingGeo, coreRingMat);
            coreRing.rotation.x = Math.PI * 0.42;
            root.add(coreRing);

            var specs = [
                { name: 'Cardiologist', color: 0x4fc1b3, radius: 1.92, speed: 0.24, angle: 0.4, tiltX: 1.18, tiltZ: 0.26 },
                { name: 'Psychologist', color: 0xd9b97a, radius: 2.38, speed: 0.18, angle: 2.1, tiltX: 1.05, tiltZ: -0.34 },
                { name: 'Pulmonologist', color: 0xa99bd8, radius: 2.82, speed: 0.15, angle: 3.7, tiltX: 1.28, tiltZ: 0.44 },
                { name: 'Neurologist', color: 0xd98b7a, radius: 3.24, speed: 0.12, angle: 5.1, tiltX: 1.10, tiltZ: -0.18 }
            ];

            var orbitals = [];
            specs.forEach(function (spec) {
                var pivot = new THREE.Group();
                pivot.rotation.x = spec.tiltX;
                pivot.rotation.z = spec.tiltZ;
                root.add(pivot);

                var ringGeo = new THREE.TorusGeometry(spec.radius, 0.0085, 8, 96);
                var ringMat = new THREE.MeshBasicMaterial({
                    color: 0x355366,
                    transparent: true,
                    opacity: 0.65
                });
                var ring = new THREE.Mesh(ringGeo, ringMat);
                pivot.add(ring);

                var nodeGeo = new THREE.SphereGeometry(0.14, 24, 24);
                var nodeMat = new THREE.MeshStandardMaterial({
                    color: spec.color,
                    roughness: 0.36,
                    metalness: 0.08
                });
                var node = new THREE.Mesh(nodeGeo, nodeMat);
                node.position.set(
                    Math.cos(spec.angle) * spec.radius,
                    Math.sin(spec.angle) * spec.radius,
                    0
                );
                pivot.add(node);

                // Subtle collar ring on specialist node
                var collarGeo = new THREE.TorusGeometry(0.22, 0.007, 8, 32);
                var collarMat = new THREE.MeshBasicMaterial({
                    color: spec.color,
                    transparent: true,
                    opacity: 0.45
                });
                var collar = new THREE.Mesh(collarGeo, collarMat);
                node.add(collar);

                orbitals.push({
                    spec: spec,
                    node: node,
                    angle: spec.angle
                });
            });

            var targetParallaxX = 0;
            var targetParallaxY = 0;
            var currentParallaxX = 0;
            var currentParallaxY = 0;

            function onPointerMove(e) {
                if (reduced) return;
                var rect = container.getBoundingClientRect();
                if (!rect.width || !rect.height) return;
                var nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
                var ny = ((e.clientY - rect.top) / rect.height) * 2 - 1;
                targetParallaxX = Math.max(-1, Math.min(1, nx)) * 0.18;
                targetParallaxY = Math.max(-1, Math.min(1, ny)) * 0.14;
            }

            function onResize() {
                if (!container || !renderer) return;
                var w = container.clientWidth || 380;
                var h = container.clientHeight || 380;
                camera.aspect = w / h;
                camera.updateProjectionMatrix();
                renderer.setSize(w, h, false);
                renderer.render(scene, camera);
            }

            if (!reduced) {
                global.addEventListener('pointermove', onPointerMove, { passive: true });
            }
            global.addEventListener('resize', onResize);

            var observer = null;
            if (typeof IntersectionObserver !== 'undefined') {
                observer = new IntersectionObserver(function (entries) {
                    if (entries[0]) {
                        orbitState.inView = entries[0].isIntersecting;
                        if (orbitState.inView && !reduced && !orbitState.running) {
                            startLoop();
                        }
                    }
                }, { threshold: 0.05 });
                observer.observe(container);
            }

            var lastTime = 0;
            var FRAME_MIN_MS = 1000 / 36; // Gentle capped framerate

            function renderFrame(now) {
                if (!orbitState.running) return;
                orbitState.rafId = global.requestAnimationFrame(renderFrame);

                if (!orbitState.inView || (typeof document !== 'undefined' && document.hidden)) {
                    return;
                }
                if (lastTime && (now - lastTime) < FRAME_MIN_MS) {
                    return;
                }
                var dt = lastTime ? Math.min(0.05, (now - lastTime) / 1000) : 0.016;
                lastTime = now;

                currentParallaxX += (targetParallaxX - currentParallaxX) * 0.06;
                currentParallaxY += (targetParallaxY - currentParallaxY) * 0.06;

                root.rotation.y = currentParallaxX * 0.9;
                root.rotation.x = currentParallaxY * 0.65;
                coreRing.rotation.z += dt * 0.18;

                for (var i = 0; i < orbitals.length; i++) {
                    var item = orbitals[i];
                    item.angle += dt * item.spec.speed;
                    item.node.position.x = Math.cos(item.angle) * item.spec.radius;
                    item.node.position.y = Math.sin(item.angle) * item.spec.radius;
                }

                renderer.render(scene, camera);
            }

            function startLoop() {
                if (reduced) {
                    renderer.render(scene, camera);
                    return;
                }
                if (orbitState.running) return;
                orbitState.running = true;
                lastTime = 0;
                orbitState.rafId = global.requestAnimationFrame(renderFrame);
            }

            renderer.render(scene, camera);
            if (!reduced) {
                startLoop();
            }

            orbitState.cleanup = function () {
                orbitState.running = false;
                if (orbitState.rafId) global.cancelAnimationFrame(orbitState.rafId);
                global.removeEventListener('pointermove', onPointerMove);
                global.removeEventListener('resize', onResize);
                if (observer) observer.disconnect();
                renderer.dispose();
            };
        }).catch(function () {
            renderStaticFallback(container);
        });
    }

    function animateViewEnter(viewEl) {
        if (!viewEl || prefersReducedMotion() || typeof document === 'undefined') return;
        var targets = viewEl.querySelectorAll('[data-reveal]');
        if (!targets || !targets.length) return;

        loadScriptOnce(GSAP_URL, 'gsap').then(function (gsap) {
            if (!gsap) return;
            gsap.fromTo(
                targets,
                { opacity: 0, y: 12 },
                { opacity: 1, y: 0, duration: 0.45, stagger: 0.055, ease: 'power2.out', clearProps: 'transform,opacity' }
            );
        }).catch(function () {
            // Leave elements visible as default
        });
    }

    if (typeof global !== 'undefined') {
        global.MedOrbisOrbit = {
            init: initOrbitScene,
            setActive: function (isActive) {
                orbitState.inView = !!isActive;
            },
            animateViewEnter: animateViewEnter
        };
    }
})(typeof window !== 'undefined' ? window : globalThis);
