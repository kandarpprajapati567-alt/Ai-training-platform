# No-Code Neural Network Studio

A free, browser-only Neural Network Studio built with React, TensorFlow.js, Chart.js, and optional Google Drive cloud storage. No backend server or billing account is required.

## Free Hosting Options

### 1. GitHub Pages (Free)
1. Push these changes to your GitHub repository.
2. Open your repository **Settings → Pages**.
3. Under **Build and deployment → Source**, choose **GitHub Actions**.
4. Your site will automatically build and publish via `.github/workflows/deploy-pages.yml`.

### 2. Netlify or Cloudflare Pages (Free)
- **Build command:** `npm run build`
- **Output directory:** `dist`
- No environment variables or server runtime required.

## Enabling Google Drive Library on Your Live Domain
If you use **Connect Drive** on your free `github.io`, `netlify.app`, or `pages.dev` URL:
1. Open your Firebase Console → **Authentication → Settings → Authorized domains** and add your published domain (for example, `yourusername.github.io`).
2. Only files created or opened by this studio (`drive.file` scope) are accessed, and sign-in tokens stay strictly in memory.

## Local Development
```bash
npm install
npm run dev
npm run build
```
