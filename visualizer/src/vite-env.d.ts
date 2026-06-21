/// <reference types="vite/client" />

declare module "3d-force-graph";

interface Window {
  __secondbrainGraphCamera?: () => { x: number; y: number; z: number } | null;
}
