Source of the Three.js scene (`static/viz.bundle.js` is built from `viz.js`).

    npm i three@0.160.0 esbuild
    npx esbuild viz.js --bundle --minify --format=iife --outfile=../static/viz.bundle.js
