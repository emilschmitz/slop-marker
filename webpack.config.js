const path = require('path');
const CopyPlugin = require('copy-webpack-plugin');

const sharedConfig = {
  devtool: 'source-map',
  experiments: {
    asyncWebAssembly: true
  },
  resolve: {
    fallback: {
      fs: false,
      path: false,
      crypto: false
    }
  }
};

module.exports = [
  {
    ...sharedConfig,
    target: 'web',
    entry: {
      content: './src/content.js',
      popup: './src/popup.js'
    },
    output: {
      filename: '[name].bundle.js',
      assetModuleFilename: 'assets/runtime/[name][contenthash][ext]',
      path: path.resolve(__dirname, 'dist'),
      clean: true
    },
    plugins: [
      new CopyPlugin({
        patterns: [
          { from: 'public', to: '.' }
        ]
      })
    ]
  },
  {
    ...sharedConfig,
    target: 'webworker',
    entry: {
      worker: './src/worker.js'
    },
    output: {
      filename: '[name].bundle.js',
      assetModuleFilename: 'assets/runtime/[name][contenthash][ext]',
      path: path.resolve(__dirname, 'dist'),
      clean: false
    }
  }
];
