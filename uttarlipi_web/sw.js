/**
 * UTTARLIPI Offline-First Service Worker
 * Pre-caches the entire UI shell, design system, and offline service modules so
 * reading, searching, highlighting, and switching installed languages work 100% offline.
 */

const CACHE_NAME = "uttarlipi-shell-v1";
const PRECACHE_ASSETS = [
  "./",
  "./index.html",
  "./manifest.webmanifest",
  "./design_system/tokens.css",
  "./design_system/components.css",
  "./app.js",
  "./services/catalog.js",
  "./services/offlineServices.js",
  "./services/stateStore.js",
  "./components/components.js",
  "./screens/screens.js",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(PRECACHE_ASSETS)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  event.respondWith(
    caches.match(event.request).then((cached) => {
      if (cached) return cached;
      return fetch(event.request).then((resp) => {
        if (resp && resp.status === 200 && resp.type === "basic") {
          const clone = resp.clone();
          caches.open(CACHE_NAME).then((c) => c.put(event.request, clone));
        }
        return resp;
      });
    })
  );
});
