const path = require('path');
const CopyPlugin = require('copy-webpack-plugin');

module.exports = {
  entry: {
    content: './src/content.js',
    worker: './src/worker.js'
  },
  output: {
    filename: '[name].bundle.js',
    assetModuleFilename: 'assets/runtime/[name][contenthash][ext]',
    path: path.resolve(__dirname, 'dist'),
    clean: true
  },
  experiments: {
    asyncWebAssembly: true
  },
  plugins: [
    new CopyPlugin({
      patterns: [
        { from: 'public', to: '.' }
      ]
    })
  ],
  resolve: {
    fallback: {
      fs: false,
      path: false,
      crypto: false
    }
  }
};
