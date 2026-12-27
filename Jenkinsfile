pipeline {
  agent any

  stages {
    stage('ML Training & Quality Gates') {
      steps {
        dir('ml') {
          sh '''
            python3 -m venv .venv
            . .venv/bin/activate
            pip install -r requirements.txt
            python -m src.pipeline
            pytest -v
          '''
        }
      }
    }

    stage('Java API Build & Tests') {
      when {
        expression { fileExists('api/pom.xml') }
      }
      steps {
        dir('api') {
          sh 'mvn -B verify'
        }
      }
    }

    stage('Web Typecheck & Build') {
      when {
        expression { fileExists('web/package.json') }
      }
      steps {
        dir('web') {
          sh 'npm ci && npm run typecheck && npm run build'
        }
      }
    }
  }
}
