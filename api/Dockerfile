# Stage 1: Build Spring Boot fat JAR with Maven & Java 21
FROM maven:3.9.9-eclipse-temurin-21 AS builder
WORKDIR /build

COPY api/pom.xml ./api/pom.xml
RUN mvn -f api/pom.xml -B dependency:go-offline

COPY api/src ./api/src
COPY ml/artifacts ./ml/artifacts
RUN mvn -f api/pom.xml -B package -DskipTests

# Stage 2: Minimal glibc JRE 21 runtime (glibc required by ONNX Runtime native library)
FROM eclipse-temurin:21-jre-jammy
WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser
COPY --from=builder /build/api/target/sentinel-ledger-api-1.0.0.jar ./app.jar
COPY ml/artifacts ./artifacts

RUN chown -R appuser:appuser /app
USER appuser

ENV SENTINEL_ARTIFACTS_DIR=/app/artifacts
ENV JAVA_OPTS="-XX:+UseZGC -XX:MaxRAMPercentage=75.0"
EXPOSE 8080

ENTRYPOINT ["sh", "-c", "java $JAVA_OPTS -jar /app/app.jar"]
